#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <sensor_msgs/msg/image.hpp>
#include <thread>
#include <uav_common_msg/msg/rect_msg.hpp>

#include "camera_image.hpp"
#include "detector_node.hpp"

namespace {
struct CameraStats {
  SteadyClock::time_point start{}, last{};
  std::vector<double> intervals;
  double model = 0, flow = 0, work = 0;

  void record(rclcpp::Logger logger, std::atomic<unsigned> &received, SteadyClock::time_point begin,
              const ard_mav::Result &result) {
    const auto now = SteadyClock::now();
    if (last == SteadyClock::time_point{}) {
      start = last = now;
      received.exchange(0);
      return;
    }
    using Ms = std::chrono::duration<double, std::milli>;
    intervals.push_back(Ms(now - last).count());
    last = now;
    work += Ms(now - begin).count();
    model += result.model_ms;
    flow += result.homography_ms;
    const double seconds = std::chrono::duration<double>(now - start).count();
    if (seconds < 1.0) return;
    std::sort(intervals.begin(), intervals.end());
    const auto n = intervals.size();
    RCLCPP_INFO(logger, "PERF input=%.1f processed=%.1f fps | interval_ms p95=%.2f max=%.2f | "
                "mean_ms work=%.2f model=%.2f flow=%.2f",
                received.exchange(0) / seconds, n / seconds, intervals[n - 1 - n / 20], intervals.back(),
                work / n, model / n, flow / n);
    start = now;
    intervals.clear();
    work = model = flow = 0;
  }
};
}  // namespace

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
                                                         ++received_count_;
                                                       }
                                                       condition_.notify_one();
                                                     });
    publish_on_frame_ = declare_parameter<bool>("publish_on_frame", false);
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate_), [this]() {
      std::lock_guard<std::mutex> lock(result_mutex_);
      publish_locked(false);
    });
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

  // Serialize the timeout heartbeat with fresh results, without locking
  // the incoming image queue while DDS sends a message.
  void publish_locked(bool new_frame) {
    if (!rclcpp::ok()) return;
    const bool stale = !has_result_ ||
        std::chrono::duration<double>(SteadyClock::now() - result_time_).count() > timeout_;
    if (publish_on_frame_ && !new_frame && !stale) return;
    auto message = stale ? invalid(result_.header) : result_;
    if (!has_result_) message.header.stamp = now();
    try {
      publisher_->publish(message);
    } catch (const rclcpp::exceptions::RCLError &error) {
      if (rclcpp::ok())
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Result publish failed: %s", error.what());
    }
  }

  void work() {
    SteadyClock::time_point previous_time{};
    std::optional<rclcpp::Time> previous_stamp;
    ProcessingFps fps;
    CameraStats stats;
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
        const auto begin = SteadyClock::now();
        auto frame = camera::as_bgr8(*image);
        auto result = tracker_->process(frame);
        const double processing_fps = fps.update();
        stats.record(get_logger(), received_count_, begin, result);
        if (result.detection) {
          const auto &box = result.detection->box;
          // Round outwards so integer publication preserves every observed box pixel.
          message.x = int(std::floor(box.x));
          message.y = int(std::floor(box.y));
          message.width = int(std::ceil(box.x + box.width)) - message.x;
          message.height = int(std::ceil(box.y + box.height)) - message.y;
        }
        if (result.mode == "LOCAL" && result.homography_ms > 0 && !result.homography_ok)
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
        std::lock_guard<std::mutex> lock(result_mutex_);
        result_ = message;
        result_time_ = received;
        has_result_ = true;
        if (publish_on_frame_) publish_locked(true);
      }
    }
  }

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
  rclcpp::Publisher<uav_common_msg::msg::RectMsg>::SharedPtr publisher_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::mutex mutex_, result_mutex_;
  std::condition_variable condition_;
  std::thread worker_;
  std::atomic<unsigned> received_count_{0};
  sensor_msgs::msg::Image::ConstSharedPtr pending_;
  SteadyClock::time_point pending_time_, result_time_;
  uav_common_msg::msg::RectMsg result_;
  bool stop_ = false, has_result_ = false, publish_on_frame_ = false;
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
