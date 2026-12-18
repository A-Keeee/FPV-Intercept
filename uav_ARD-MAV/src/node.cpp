#include <condition_variable>
#include <mutex>
#include <sensor_msgs/msg/image.hpp>
#include <thread>
#include <uav_common_msg/msg/rect_msg.hpp>

#include "camera_image.hpp"
#include "detector_node.hpp"

class ArdMavNode : public DetectorNode {
 public:
  ArdMavNode() {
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
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate_), [this]() { publish(); });
    RCLCPP_INFO(get_logger(), "ARD-MAV ready (%s): %s -> %s", settings_.provider.c_str(), image_topic.c_str(),
                publisher_->get_topic_name());
    RCLCPP_INFO(get_logger(), "Local-first search: patience=%d, global interval=%d, motion fallback=%s",
                settings_.local_patience, settings_.global_search_interval,
                settings_.motion_fallback ? "on" : "off");
    RCLCPP_INFO(get_logger(), "Target-sized ROI: minimum=%d, padding=%.2f, missed-frame growth=%d",
                settings_.crop_size, settings_.roi_padding, settings_.roi_growth);
    RCLCPP_INFO(get_logger(), "Large-target LOCAL_FULL=%s: FOV enter/exit=%.2f/%.2f, ROI fill=%.2f/%.2f",
                settings_.enable_local_full ? "on" : "off",
                settings_.full_frame_enter_ratio, settings_.full_frame_exit_ratio,
                settings_.roi_fill_enter_ratio, settings_.roi_fill_exit_ratio);
    worker_ = std::thread([this]() { work(); });
  }

  void run() {
    if (test_mode_)
      run_video_test();
    else
      run_with_preview([this] { rclcpp::spin(shared_from_this()); });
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
        auto frame = camera::as_bgr8(*image);
        auto result = tracker_->process(frame);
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
        if (debug_->get_subscription_count() > 0)
          debug_->publish(camera::debug_image(image->header, draw_with_fps(frame, result, processing_fps)));
        if (show_) submit_preview(std::move(frame), std::move(result), processing_fps, image);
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
  }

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
  bool stop_ = false, has_result_ = false;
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
  if (rclcpp::ok()) rclcpp::shutdown();
  return status;
}
