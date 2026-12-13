#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include "uav_ard_mav/tracker.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

double milliseconds(Clock::duration duration) {
  return std::chrono::duration<double, std::milli>(duration).count();
}

struct Options {
  std::filesystem::path video, models, csv = "frames.csv", engines;
  std::string provider = "cuda", mode = "all", decoder = "ffmpeg", precision = "fp32";
  int maximum = 0, threads = 4;
  bool cuda_preprocess = false, cuda_flow = false;
};

int parse_number(const std::string &value, const char *name, int minimum) {
  size_t consumed = 0;
  const int number = std::stoi(value, &consumed);
  if (consumed != value.size() || number < minimum)
    throw std::invalid_argument(std::string("Invalid ") + name + ": " + value);
  return number;
}

Options parse_options(int argc, char **argv) {
  if (argc < 3) throw std::invalid_argument("VIDEO and MODEL_DIR are required");
  Options options;
  options.video = argv[1];
  options.models = argv[2];
  int i = 3;
  const auto positional = [&]() { return i < argc && std::string(argv[i]).rfind("--", 0) != 0; };
  if (positional()) options.maximum = parse_number(argv[i++], "MAX_FRAMES", 0);
  if (positional()) options.csv = argv[i++];
  if (positional()) options.provider = argv[i++];
  for (; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--cuda-preprocess") {
      options.cuda_preprocess = true;
    } else if (flag == "--cuda-flow") {
      options.cuda_flow = true;
    } else {
      if (++i == argc) throw std::invalid_argument("Missing value for " + flag);
      const std::string value = argv[i];
      if (flag == "--mode") options.mode = value;
      else if (flag == "--decoder") options.decoder = value;
      else if (flag == "--engine-dir") options.engines = value;
      else if (flag == "--precision") options.precision = value;
      else if (flag == "--threads") options.threads = parse_number(value, "thread count", 1);
      else throw std::invalid_argument("Unknown option: " + flag);
    }
  }
  if (options.mode != "all" && options.mode != "latest")
    throw std::invalid_argument("--mode must be all or latest");
  if (options.decoder != "auto" && options.decoder != "ffmpeg" && options.decoder != "nvdec")
    throw std::invalid_argument("--decoder must be auto, ffmpeg or nvdec");
  if (options.precision != "fp32" && options.precision != "fp16")
    throw std::invalid_argument("--precision must be fp32 or fp16");
  if (options.provider == "tensorrt" && options.engines.empty())
    throw std::invalid_argument("TensorRT requires --engine-dir");
  if (options.provider != "tensorrt" && (options.cuda_preprocess || options.precision != "fp32"))
    throw std::invalid_argument("CUDA preprocessing and FP16 require the tensorrt provider");
  return options;
}

std::string gst_quote(const std::string &path) {
  std::string quoted = "\"";
  for (char character : path) {
    if (character == '\\' || character == '"') quoted += '\\';
    quoted += character;
  }
  return quoted + '"';
}

cv::VideoCapture open_video(const Options &options, std::string &decoder) {
  cv::VideoCapture capture;
  if (options.decoder != "ffmpeg") {
    const std::string pipeline = "filesrc location=" + gst_quote(options.video.string()) +
        " ! qtdemux ! h264parse ! nvv4l2decoder enable-max-performance=true"
        " ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR"
        " ! appsink max-buffers=1 drop=false sync=false";
    if (capture.open(pipeline, cv::CAP_GSTREAMER)) {
      decoder = "nvdec";
      return capture;
    }
    if (options.decoder == "nvdec") throw std::runtime_error("Cannot open H.264 NVDEC pipeline");
    std::cerr << "NVDEC unavailable, using FFmpeg\n";
  }
  if (!capture.open(options.video.string(), cv::CAP_FFMPEG)) throw std::runtime_error("Cannot open video");
  decoder = "ffmpeg";
  return capture;
}

struct Frame {
  int index = 0;
  cv::Mat image;
  Clock::time_point arrived;
};

class LatestFrames {
 public:
  LatestFrames(cv::VideoCapture &capture, int maximum, double fps)
      : capture_(capture), maximum_(maximum), period_(std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(1.0 / fps))), worker_([this] { produce(); }) {}

  ~LatestFrames() {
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
    return std::exchange(pending_, std::nullopt);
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
        condition_.wait_until(lock, deadline, [this] { return stopped_; });
        if (stopped_) return;
        frame.index = ++input_;
        frame.arrived = Clock::now();
        if (input_ == 1) first_arrival_ = frame.arrived;
        last_arrival_ = frame.arrived;
        if (pending_) ++dropped_;
        pending_ = std::move(frame);
        if (pending_->arrived - deadline >= period_) deadline = pending_->arrived;
        deadline += period_;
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

struct Timings {
  std::vector<double> model, tracker, homography, latency;
  int detected = 0;
};

void write_frame(std::ostream &csv, const Frame &frame, const ard_mav::Result &r, double tracker_ms, double latency_ms) {
  csv << frame.index << ',' << r.mode << ',' << r.next_mode << ',' << r.branch << ',' << bool(r.detection) << ',';
  if (r.detection) {
    const auto &b = r.detection->box;
    csv << b.x << ',' << b.y << ',' << b.x + b.width << ',' << b.y + b.height << ',' << r.detection->score;
  } else {
    csv << ",,,,";
  }
  csv << ',' << r.lost << ',';
  if (r.roi) csv << r.roi->x << ',' << r.roi->y << ',' << r.roi->width;
  else csv << ",,";
  csv << ',';
  if (r.predicted) csv << r.predicted->x << ',' << r.predicted->y;
  else csv << ',';
  csv << ',' << r.homography_ok << ',' << r.motion.called << ',' << r.motion.homography_ok << ','
      << r.motion.candidates << ',' << r.motion.motion_pass << ',' << r.motion.cnn_pass << ','
      << r.target_fov_ratio << ',' << r.target_roi_fill << ',';
  if (r.roi) csv << r.roi->width << ',' << r.roi->height;
  else csv << ',';
  csv << ',' << tracker_ms << ',' << r.model_ms << ',' << r.homography_ms << ',' << latency_ms << '\n';
}

void print_percentiles(const std::string &name, std::vector<double> &samples) {
  if (samples.empty()) return;
  std::sort(samples.begin(), samples.end());
  const auto percentile = [&](double p) { return samples[size_t(std::ceil(p * samples.size())) - 1]; };
  std::cout << ' ' << name << "_p50_ms=" << percentile(0.5) << ' ' << name << "_p95_ms=" << percentile(0.95);
}

std::string detector_path(const Options &options, const std::string &stem) {
  if (options.provider == "tensorrt")
    return (options.engines / (stem + "_" + options.precision + ".engine")).string();
  return (options.models / (stem + ".onnx")).string();
}

int run(const Options &options) {
  ard_mav::Settings settings;
  settings.provider = options.provider;
  settings.threads = options.threads;
  settings.cuda_preprocess = options.cuda_preprocess;
  settings.cuda_optical_flow = options.cuda_flow;
  cv::setNumThreads(settings.threads);
  ard_mav::Tracker tracker(detector_path(options, "global_best"), detector_path(options, "local_multiscale_ft_20261030"),
                           (options.models / "Net_best.onnx").string(), settings);
  std::string decoder;
  auto capture = open_video(options, decoder);
  const double fps = capture.get(cv::CAP_PROP_FPS);
  if (options.mode == "latest" && (!std::isfinite(fps) || fps <= 0))
    throw std::runtime_error("Latest-frame mode requires a positive source FPS");

  std::ofstream csv(options.csv);
  if (!csv) throw std::runtime_error("Cannot create CSV: " + options.csv.string());
  csv << "frame,mode,next_mode,branch,detected,x1,y1,x2,y2,score,lost_frames,roi_x,roi_y,roi_side,"
         "predicted_x,predicted_y,homography_ok,motion_called,motion_homography_ok,candidates,motion_pass,"
         "cnn_pass,target_fov_ratio,target_roi_fill,roi_width,roi_height,tracker_ms,model_ms,homography_ms,latency_ms\n";
  csv << std::setprecision(9);

  Timings timings;
  int count = 0, input = 0, dropped = 0;
  double input_fps = 0.0;
  const auto begin = Clock::now();
  const auto process = [&](const Frame &frame) {
    const auto start = Clock::now();
    const auto result = tracker.process(frame.image);
    const auto finish = Clock::now();
    ++count;
    timings.detected += bool(result.detection);
    timings.tracker.push_back(milliseconds(finish - start));
    timings.model.push_back(result.model_ms);
    if (result.homography_ms > 0) timings.homography.push_back(result.homography_ms);
    timings.latency.push_back(milliseconds(finish - frame.arrived));
    write_frame(csv, frame, result, timings.tracker.back(), timings.latency.back());
  };
  if (options.mode == "latest") {
    LatestFrames frames(capture, options.maximum, fps);
    while (auto frame = frames.next()) process(*frame);
    input = frames.input_count();
    dropped = frames.dropped_count();
    input_fps = frames.input_fps();
  } else {
    Frame frame;
    while ((!options.maximum || count < options.maximum) && capture.read(frame.image)) {
      frame.index = ++input;
      frame.arrived = Clock::now();
      process(frame);
    }
  }
  csv.flush();
  if (!csv) throw std::runtime_error("Cannot write CSV: " + options.csv.string());
  if (count == 0) throw std::runtime_error("No decoded frames");
  const double elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
  if (options.mode == "all") input_fps = input / elapsed;
  std::cout << std::fixed << std::setprecision(3)
            << "provider=" << settings.provider << " precision=" << options.precision << " decoder=" << decoder
            << " mode=" << options.mode << " cuda_preprocess=" << options.cuda_preprocess
            << " cuda_flow=" << options.cuda_flow << " threads=" << options.threads
            << " source_fps=" << fps << " decoded=" << input << " processed=" << count << " dropped=" << dropped
            << " drop_percent=" << 100.0 * dropped / input << " detected=" << timings.detected
            << " wall_s=" << elapsed << " input_fps=" << input_fps << " processed_fps=" << count / elapsed;
  print_percentiles("tracker", timings.tracker);
  print_percentiles("model", timings.model);
  print_percentiles("homography", timings.homography);
  print_percentiles("latency", timings.latency);
  std::cout << '\n';
  return 0;
}
}  // namespace

int main(int argc, char **argv) {
  try {
    return run(parse_options(argc, argv));
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\nUsage: ard_mav_video VIDEO MODEL_DIR [MAX_FRAMES=0] [CSV=frames.csv]"
                 " [PROVIDER=cuda] [--mode all|latest] [--decoder auto|ffmpeg|nvdec] [--engine-dir DIR]"
                 " [--precision fp32|fp16] [--cuda-preprocess] [--cuda-flow] [--threads N]\n";
    return 1;
  }
}
