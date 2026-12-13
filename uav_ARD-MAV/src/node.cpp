#include <cv_bridge/cv_bridge.h>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <thread>
#include <type_traits>
#include <uav_common_msg/msg/rect_msg.hpp>

#include "uav_ard_mav/tracker.hpp"

using SteadyClock = std::chrono::steady_clock;

namespace {

class ProcessingFps {
 public:
  double update() {
    const auto now = SteadyClock::now();
    if (!window_start_) {
      window_start_ = now;
      return fps_;
    }
    ++frames_;
    const double elapsed = std::chrono::duration<double>(now - *window_start_).count();
    if (elapsed >= 0.5) {
      fps_ = frames_ / elapsed;
      frames_ = 0;
      window_start_ = now;
    }
    return fps_;
  }

 private:
  std::optional<SteadyClock::time_point> window_start_;
  int frames_ = 0;
  double fps_ = 0.0;
};

cv::Mat draw_with_fps(const cv::Mat &frame, const ard_mav::Result &result, double fps) {
  auto canvas = ard_mav::draw_result(frame, result);
  const auto label = fps > 0 ? cv::format("FPS: %.1f", fps) : std::string("FPS: --");
  cv::putText(canvas, label, {15, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 0, 0}, 4, cv::LINE_AA);
  cv::putText(canvas, label, {15, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {255, 255, 0}, 2, cv::LINE_AA);
  return canvas;
}

}  // namespace

class ArdMavNode : public rclcpp::Node {
 public:
  ArdMavNode() : Node("uav_ard_mav") {
    ard_mav::Settings settings;
    auto parameter = [this](auto &value, const std::string &name) {
      using T = std::decay_t<decltype(value)>;
      if constexpr (std::is_same_v<T, float>)
        value = float(declare_parameter<double>(name, value));
      else
        value = declare_parameter<T>(name, value);
    };
    parameter(settings.imgsz, "imgsz");
    parameter(settings.global_conf, "global_conf");
    parameter(settings.local_conf, "local_conf");
    parameter(settings.crop_size, "crop_size");
    parameter(settings.roi_growth, "roi_growth");
    parameter(settings.roi_padding, "roi_padding");
    parameter(settings.local_patience, "local_patience");
    parameter(settings.global_search_interval, "global_search_interval");
    parameter(settings.motion_fallback, "motion_fallback");
    parameter(settings.enable_local_full, "enable_local_full");
    parameter(settings.local_full_model, "local_full_model");
    parameter(settings.full_frame_enter_ratio, "full_frame_enter_ratio");
    parameter(settings.full_frame_exit_ratio, "full_frame_exit_ratio");
    parameter(settings.roi_fill_enter_ratio, "roi_fill_enter_ratio");
    parameter(settings.roi_fill_exit_ratio, "roi_fill_exit_ratio");
    parameter(settings.process_noise, "kalman.process_noise");
    parameter(settings.measurement_noise, "kalman.measurement_noise");
    parameter(settings.initial_covariance, "kalman.initial_covariance");
    parameter(settings.grid_columns, "motion.grid_columns");
    parameter(settings.grid_rows, "motion.grid_rows");
    parameter(settings.min_matches, "motion.min_matches");
    parameter(settings.ransac_threshold, "motion.ransac_threshold");
    parameter(settings.difference_threshold, "motion.difference_threshold");
    parameter(settings.light_coefficient, "motion.light_coefficient");
    parameter(settings.background_coefficient, "motion.background_coefficient");
    parameter(settings.min_area, "motion.min_area");
    parameter(settings.merge_distance, "motion.merge_distance");
    parameter(settings.angle_variance, "motion.angle_variance");
    parameter(settings.speed_variance, "motion.speed_variance");
    parameter(settings.min_speed, "motion.min_speed");
    parameter(settings.open_iterations, "motion.open_iterations");
    parameter(settings.close_iterations, "motion.close_iterations");
    parameter(settings.provider, "provider");
    parameter(settings.device_id, "device_id");
    parameter(settings.threads, "threads");
    settings.validate();
    const auto share = std::filesystem::path(ament_index_cpp::get_package_share_directory("uav_ard_mav"));
    const auto precision = declare_parameter<std::string>("precision", "fp32");
    const auto resolve_model = [&](const std::filesystem::path &path) {
      return (path.is_relative() ? share / path : path).string();
    };
    const auto onnx_path = [&](const std::string &key, const std::string &filename) {
      return resolve_model(declare_parameter<std::string>(key, "models/" + filename));
    };
    const auto classifier = onnx_path("classifier_model", "Net_best.onnx");
    std::string global, local, full_global, full_local, full_multi;
    if (settings.provider == "tensorrt") {
      if (precision != "fp32" && precision != "fp16")
        throw std::invalid_argument("TensorRT precision must be fp32 or fp16");
      const auto engine_path = [&](const std::string &key, const std::string &fallback) {
        auto path = std::filesystem::path(declare_parameter<std::string>("tensorrt." + key, fallback));
        if (path.extension() != ".engine") path += "_" + precision + ".engine";
        return resolve_model(path);
      };
      global = engine_path("global_model", "models/global_best");
      local = engine_path("local_model", "models/local_multiscale_ft_20261030");
      full_global = engine_path("local_full_models.global", global);
      full_local = engine_path("local_full_models.local", local);
      full_multi = engine_path("local_full_models.local-multi", "models/local_multiscale_ft_20261030");
    } else {
      global = onnx_path("global_model", "global_best.onnx");
      local = onnx_path("local_model", "local_multiscale_ft_20261030.onnx");
      full_global = onnx_path("local_full_models.global", "global_best.onnx");
      full_local = onnx_path("local_full_models.local", "local_best.onnx");
      full_multi = onnx_path("local_full_models.local-multi", "local_multiscale_ft_20261030.onnx");
    }
    const auto &full_model = settings.local_full_model == "global" ? full_global :
                            settings.local_full_model == "local" ? full_local : full_multi;
    test_mode_ = declare_parameter<bool>("test_mode", false);
    test_video_ = declare_parameter<std::string>("test_video", "phantom12.mp4");
    if (test_mode_) {
      if (test_video_.is_relative() && !std::filesystem::is_regular_file(test_video_))
        test_video_ = share / test_video_;
      if (!std::filesystem::is_regular_file(test_video_))
        throw std::runtime_error("Cannot find test_video: " + test_video_.string());
      test_video_ = std::filesystem::absolute(test_video_);
    }
    timeout_ = declare_parameter<double>("image_timeout", 0.5);
    const double rate = declare_parameter<double>("publish_rate", 60.0);
    show_ = declare_parameter<bool>("show", true);
    show_width_ = declare_parameter<int>("show_width", 960);
    show_height_ = declare_parameter<int>("show_height", 540);
    if (!test_mode_ && (!std::isfinite(timeout_) || timeout_ <= 0 || !std::isfinite(rate) || rate <= 0 || rate > 1000))
      throw std::invalid_argument("image_timeout must be positive; publish_rate must be in (0,1000]");
    if (show_width_ < 1 || show_height_ < 1)
      throw std::invalid_argument("Require show_width > 0 and show_height > 0");
    RCLCPP_INFO(get_logger(), "Loading and warming detector models (%s, fixed input %dx%d, 3 runs each)",
                settings.provider.c_str(), settings.imgsz, settings.imgsz);
    RCLCPP_INFO(get_logger(), "Detector models: global=%s, local=%s", global.c_str(), local.c_str());
    tracker_ = std::make_unique<ard_mav::Tracker>(global, local, classifier, settings, full_model);
    RCLCPP_INFO(get_logger(), "Detector warmup complete");
    RCLCPP_INFO(get_logger(), "LOCAL_FULL model=%s, confidence=%.3f: %s", settings.local_full_model.c_str(),
                settings.local_full_model == "global" ? settings.global_conf : settings.local_conf,
                full_model.c_str());
    if (test_mode_) return;

    const auto image_topic = declare_parameter<std::string>("image_topic", "/camera/image");
    publisher_ = create_publisher<uav_common_msg::msg::RectMsg>(
        declare_parameter<std::string>("result_topic", "/camera_detect_result"), 10);
    debug_ = create_publisher<sensor_msgs::msg::Image>(
        declare_parameter<std::string>("debug_topic", "/uav_ard_mav/debug_image"), rclcpp::SensorDataQoS());
    // The worker consumes the newest frame only; inference never blocks the result timer.
    subscription_ =
        create_subscription<sensor_msgs::msg::Image>(image_topic, rclcpp::SensorDataQoS().keep_last(1),
                                                     [this](sensor_msgs::msg::Image::ConstSharedPtr message) {
                                                       {
                                                         std::lock_guard<std::mutex> lock(mutex_);
                                                         pending_ = std::move(message);
                                                         pending_time_ = SteadyClock::now();
                                                       }
                                                       condition_.notify_one();
                                                     });
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate), [this]() { publish(); });
    RCLCPP_INFO(get_logger(), "ARD-MAV ready (%s): %s -> %s", settings.provider.c_str(), image_topic.c_str(),
                publisher_->get_topic_name());
    RCLCPP_INFO(get_logger(), "Local-first search: patience=%d, global interval=%d, motion fallback=%s",
                settings.local_patience, settings.global_search_interval,
                settings.motion_fallback ? "on" : "off");
    RCLCPP_INFO(get_logger(), "Target-sized ROI: minimum=%d, padding=%.2f, missed-frame growth=%d",
                settings.crop_size, settings.roi_padding, settings.roi_growth);
    RCLCPP_INFO(get_logger(), "Large-target LOCAL_FULL=%s: FOV enter/exit=%.2f/%.2f, ROI fill=%.2f/%.2f",
                settings.enable_local_full ? "on" : "off",
                settings.full_frame_enter_ratio, settings.full_frame_exit_ratio,
                settings.roi_fill_enter_ratio, settings.roi_fill_exit_ratio);
    worker_ = std::thread([this]() { work(); });
  }

  void run() {
    if (test_mode_)
      run_video_test();
    else
      rclcpp::spin(shared_from_this());
  }

  ~ArdMavNode() override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    condition_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

 private:
  void run_video_test() {
    cv::VideoCapture capture(test_video_.string());
    if (!capture.isOpened()) throw std::runtime_error("Cannot open test_video: " + test_video_.string());
    if (!rclcpp::ok()) return;
    constexpr auto window = "ARD-MAV Video Test";
    cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::resizeWindow(window, show_width_, show_height_);
    // GTK reports whether the window still exists through WND_PROP_AUTOSIZE.
    const bool can_check_window = cv::getWindowProperty(window, cv::WND_PROP_AUTOSIZE) >= 0.0;
    RCLCPP_INFO(get_logger(), "Testing video: %s (Esc or Q to stop)", test_video_.c_str());
    ProcessingFps fps;
    cv::Mat frame;
    std::size_t frames = 0;
    const auto start = SteadyClock::now();
    while (rclcpp::ok() && capture.read(frame)) {
      const auto result = tracker_->process(frame);
      ++frames;
      cv::imshow(window, draw_with_fps(frame, result, fps.update()));
      const int key = cv::waitKey(1);
      const bool closed = can_check_window && cv::getWindowProperty(window, cv::WND_PROP_AUTOSIZE) < 0.0;
      if (key == 27 || key == 'q' || key == 'Q' || closed)
        break;
    }
    const double elapsed = std::chrono::duration<double>(SteadyClock::now() - start).count();
    cv::destroyAllWindows();
    if (frames == 0 && rclcpp::ok()) throw std::runtime_error("No frames decoded from test_video: " + test_video_.string());
    RCLCPP_INFO(get_logger(), "Video test finished: %zu frames, %.1f average FPS", frames, frames / elapsed);
  }

  static uav_common_msg::msg::RectMsg invalid(const std_msgs::msg::Header &header) {
    uav_common_msg::msg::RectMsg message;
    message.header = header;
    message.x = message.y = message.width = message.height = -1;
    message.depth = 0;
    return message;
  }

  void publish() {
    uav_common_msg::msg::RectMsg message;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      message = result_;
      if (!has_result_ || std::chrono::duration<double>(SteadyClock::now() - result_time_).count() > timeout_)
        message = invalid(message.header);
      if (!has_result_) message.header.stamp = now();
    }
    publisher_->publish(message);
  }

  void work() {
    SteadyClock::time_point previous_time{};
    std::optional<rclcpp::Time> previous_stamp;
    bool window_initialized = false;
    ProcessingFps fps;
    while (true) {
      sensor_msgs::msg::Image::ConstSharedPtr image;
      SteadyClock::time_point received;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this]() { return stop_ || bool(pending_); });
        if (stop_) break;
        image = std::move(pending_);
        received = pending_time_;
      }
      auto message = invalid(image->header);
      try {
        const rclcpp::Time stamp(image->header.stamp);
        if (previous_stamp && (stamp < *previous_stamp || (stamp - *previous_stamp).seconds() > timeout_ ||
                               std::chrono::duration<double>(received - previous_time).count() > timeout_))
          tracker_->reset();
        previous_stamp = stamp;
        previous_time = received;
        const auto frame = cv_bridge::toCvShare(image, sensor_msgs::image_encodings::BGR8);
        const auto result = tracker_->process(frame->image);
        const double processing_fps = fps.update();
        if (result.detection) {
          const auto &box = result.detection->box;
          // Round outwards so integer publication preserves every observed box pixel.
          message.x = int(std::floor(box.x));
          message.y = int(std::floor(box.y));
          message.width = int(std::ceil(box.x + box.width)) - message.x;
          message.height = int(std::ceil(box.y + box.height)) - message.y;
        }
        if (result.mode == "LOCAL" && !result.homography_ok)
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                               "ROI homography failed; velocity prediction only");
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000, "%s/%s -> %s, lost=%d, fov=%.3f, roi_fill=%.3f, motion=%d/%d/%d",
                             result.mode.c_str(), result.branch.c_str(), result.next_mode.c_str(),
                             result.lost, result.target_fov_ratio, result.target_roi_fill,
                             result.motion.candidates, result.motion.motion_pass,
                             result.motion.cnn_pass);
        if (show_ || debug_->get_subscription_count() > 0) {
          auto canvas = draw_with_fps(frame->image, result, processing_fps);
          if (debug_->get_subscription_count() > 0)
            debug_->publish(*cv_bridge::CvImage(image->header, "bgr8", canvas).toImageMsg());
          if (show_) {
            if (!window_initialized) {
              cv::namedWindow("ARD-MAV", cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
              cv::resizeWindow("ARD-MAV", show_width_, show_height_);
              window_initialized = true;
            }
            cv::imshow("ARD-MAV", canvas);
            cv::waitKey(1);
          }
        }
      } catch (const std::exception &error) {
        tracker_->reset();
        message = invalid(image->header);
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Frame rejected: %s", error.what());
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        result_ = message;
        result_time_ = received;
        has_result_ = true;
      }
    }
    if (show_) cv::destroyAllWindows();
  }

  std::unique_ptr<ard_mav::Tracker> tracker_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
  rclcpp::Publisher<uav_common_msg::msg::RectMsg>::SharedPtr publisher_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::thread worker_;
  sensor_msgs::msg::Image::ConstSharedPtr pending_;
  SteadyClock::time_point pending_time_, result_time_;
  uav_common_msg::msg::RectMsg result_;
  std::filesystem::path test_video_;
  int show_width_ = 960, show_height_ = 540;
  bool stop_ = false, has_result_ = false, show_ = true, test_mode_ = false;
  double timeout_ = 0.5;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    std::make_shared<ArdMavNode>()->run();
  } catch (const std::exception &error) {
    RCLCPP_FATAL(rclcpp::get_logger("uav_ard_mav"), "%s", error.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
