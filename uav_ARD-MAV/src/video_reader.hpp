#pragma once

#include <chrono>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <opencv2/videoio.hpp>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace replay {
using Clock = std::chrono::steady_clock;

inline std::string gst_quote(const std::string &path) {
  std::string quoted = "\"";
  for (char character : path) {
    if (character == '\\' || character == '"') quoted += '\\';
    quoted += character;
  }
  return quoted + '"';
}

inline cv::VideoCapture open_video(const std::filesystem::path &video, const std::string &requested,
                                   std::string &decoder) {
  cv::VideoCapture capture;
  if (requested != "ffmpeg" && requested != "auto" && requested != "nvdec")
    throw std::invalid_argument("Video decoder must be auto, ffmpeg or nvdec");
  if (requested != "ffmpeg") {
    const std::string pipeline = "filesrc location=" + gst_quote(video.string()) +
        " ! qtdemux ! h264parse ! nvv4l2decoder enable-max-performance=true"
        " ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR"
        " ! appsink max-buffers=1 drop=false sync=false";
    if (capture.open(pipeline, cv::CAP_GSTREAMER)) {
      decoder = "nvdec";
      return capture;
    }
    if (requested == "nvdec") throw std::runtime_error("Cannot open H.264 NVDEC pipeline");
    std::cerr << "NVDEC unavailable, using FFmpeg\n";
  }
  if (!capture.open(video.string(), cv::CAP_FFMPEG)) throw std::runtime_error("Cannot open video");
  decoder = "ffmpeg";
  return capture;
}

struct Frame {
  int index = 0;
  cv::Mat image;
  Clock::time_point arrived;
};

class VideoFrames {
 public:
  VideoFrames(cv::VideoCapture &capture, int maximum = 0, double replay_fps = 0.0)
      : capture_(capture), maximum_(maximum), period_(std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(replay_fps > 0 ? 1.0 / replay_fps : 0.0))), worker_([this] { produce(); }) {}

  ~VideoFrames() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopped_ = true;
    }
    condition_.notify_all();
    worker_.join();
  }

  std::optional<Frame> next() {
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [this] { return pending_.has_value() || done_; });
    if (failure_) std::rethrow_exception(failure_);
    auto frame = std::exchange(pending_, std::nullopt);
    lock.unlock();
    condition_.notify_one();
    return frame;
  }

  int input_count() const { return input_; }
  int dropped_count() const { return dropped_; }
  double input_fps() const {
    if (input_ < 2) return 0.0;
    return (input_ - 1) / std::chrono::duration<double>(last_arrival_ - first_arrival_).count();
  }

 private:
  void produce() {
    try {
      auto deadline = Clock::now();
      while (!maximum_ || input_ < maximum_) {
        Frame frame;
        if (!capture_.read(frame.image)) break;
        std::unique_lock<std::mutex> lock(mutex_);
        // Unpaced files apply backpressure: never overwrite an unprocessed frame.
        if (period_ == Clock::duration::zero())
          condition_.wait(lock, [this] { return stopped_ || !pending_; });
        else
          condition_.wait_until(lock, deadline, [this] { return stopped_; });
        if (stopped_) return;
        frame.index = ++input_;
        frame.arrived = Clock::now();
        if (input_ == 1) first_arrival_ = frame.arrived;
        last_arrival_ = frame.arrived;
        if (pending_) ++dropped_;
        pending_ = std::move(frame);
        if (period_ != Clock::duration::zero()) {
          if (pending_->arrived - deadline >= period_) deadline = pending_->arrived;
          deadline += period_;
        }
        lock.unlock();
        condition_.notify_all();
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      failure_ = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      done_ = true;
    }
    condition_.notify_all();
  }

  cv::VideoCapture &capture_;
  int maximum_;
  Clock::duration period_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::optional<Frame> pending_;
  std::exception_ptr failure_;
  bool stopped_ = false, done_ = false;
  int input_ = 0, dropped_ = 0;
  Clock::time_point first_arrival_, last_arrival_;
  std::thread worker_;
};

}  // namespace replay
