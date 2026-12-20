#pragma once

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <type_traits>

#include "uav_ard_mav/tracker.hpp"

using SteadyClock = std::chrono::steady_clock;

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

inline cv::Mat draw_with_fps(const cv::Mat &frame, const ard_mav::Result &result, double fps) {
  auto canvas = ard_mav::draw_result(frame, result);
  const auto label = fps > 0 ? cv::format("FPS: %.1f", fps) : std::string("FPS: --");
  cv::putText(canvas, label, {15, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 0, 0}, 4, cv::LINE_AA);
  cv::putText(canvas, label, {15, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {255, 255, 0}, 2, cv::LINE_AA);
  return canvas;
}

class DetectorNode : public rclcpp::Node {
 public:
  DetectorNode() : Node("uav_ard_mav") {
    auto &settings = settings_;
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
    parameter(settings.skip_full_roi_flow, "motion.skip_full_roi_flow");
    parameter(settings.ransac_max_iters, "motion.ransac_max_iters");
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
#ifdef ARD_MAV_OPENCV_CUDA
    const bool gpu = declare_parameter<bool>("video_cuda", true) && settings.provider == "tensorrt";
    settings.cuda_preprocess = settings.cuda_optical_flow = gpu;
#endif
    RCLCPP_INFO(get_logger(), "%s CUDA preprocessing=%d optical_flow=%d",
                test_mode_ ? "Video" : "Camera", settings.cuda_preprocess, settings.cuda_optical_flow);
    settings.validate();
    cv::setNumThreads(settings.threads);
    timeout_ = declare_parameter<double>("image_timeout", 0.5);
    rate_ = declare_parameter<double>("publish_rate", 60.0);
    show_ = declare_parameter<bool>("show", true);
    show_width_ = declare_parameter<int>("show_width", 960);
    show_height_ = declare_parameter<int>("show_height", 540);
    if (!test_mode_ && (!std::isfinite(timeout_) || timeout_ <= 0 || !std::isfinite(rate_) || rate_ <= 0 || rate_ > 1000))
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
  }

  void run_video_test();

 protected:
  void submit_preview(cv::Mat image, ard_mav::Result result, double fps,
                      std::shared_ptr<const void> owner = {});
  std::size_t run_with_preview(const std::function<void()> &process);

  ard_mav::Settings settings_;
  std::unique_ptr<ard_mav::Tracker> tracker_;
  std::filesystem::path test_video_;
  int show_width_ = 960, show_height_ = 540;
  bool show_ = true, test_mode_ = false;
  double timeout_ = 0.5, rate_ = 60.0;

 private:
  struct Preview {
    // A BGR8 camera view borrows the ROS message buffer until rendering finishes.
    std::shared_ptr<const void> owner;
    cv::Mat image;
    ard_mav::Result result;
    double fps;
    cv::Mat render(int width, int height);
  };
  std::mutex preview_mutex_;
  std::condition_variable preview_ready_;
  std::optional<Preview> preview_;
};
