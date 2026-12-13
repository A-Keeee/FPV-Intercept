#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "uav_ard_mav/tracker.hpp"
#include "video_reader.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using replay::Frame;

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
  auto capture = replay::open_video(options.video, options.decoder, decoder);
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
  {
    replay::VideoFrames frames(capture, options.maximum, options.mode == "latest" ? fps : 0.0);
    while (auto frame = frames.next()) process(*frame);
    input = frames.input_count();
    dropped = frames.dropped_count();
    input_fps = frames.input_fps();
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
