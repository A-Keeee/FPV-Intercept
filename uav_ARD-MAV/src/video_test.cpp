#include "detector_node.hpp"
#include "video_reader.hpp"

#include <future>

#ifdef ARD_MAV_SDL_PREVIEW
#include <SDL.h>
#endif

namespace {
constexpr auto title = "ARD-MAV";

// The Jetson CUDA build of OpenCV has no HighGUI backend.
#ifdef ARD_MAV_SDL_PREVIEW
class Window {
 public:
  Window(int width, int height) {
    if (SDL_Init(SDL_INIT_VIDEO)) throw std::runtime_error(SDL_GetError());
    window_.reset(SDL_CreateWindow(title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                   width, height, SDL_WINDOW_RESIZABLE));
    if (window_) renderer_.reset(SDL_CreateRenderer(window_.get(), -1, 0));
    if (!renderer_) throw std::runtime_error(SDL_GetError());
  }
  ~Window() {
    texture_.reset();
    renderer_.reset();
    window_.reset();
    SDL_Quit();
  }

  bool poll() {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_QUIT || (event.type == SDL_KEYDOWN &&
          (event.key.keysym.sym == SDLK_ESCAPE || event.key.keysym.sym == SDLK_q))) return false;
    }
    return true;
  }
  void display(const cv::Mat &image) {
    if (size_ != image.size()) {
      size_ = image.size();
      SDL_RenderSetLogicalSize(renderer_.get(), image.cols, image.rows);
      texture_.reset(SDL_CreateTexture(renderer_.get(), SDL_PIXELFORMAT_BGR24, SDL_TEXTUREACCESS_STREAMING,
                                       image.cols, image.rows));
    }
    if (!texture_ || SDL_UpdateTexture(texture_.get(), nullptr, image.data, int(image.step)) ||
        SDL_RenderClear(renderer_.get()) || SDL_RenderCopy(renderer_.get(), texture_.get(), nullptr, nullptr))
      throw std::runtime_error(SDL_GetError());
    SDL_RenderPresent(renderer_.get());
  }

 private:
  cv::Size size_;
  std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window_{nullptr, SDL_DestroyWindow};
  std::unique_ptr<SDL_Renderer, decltype(&SDL_DestroyRenderer)> renderer_{nullptr, SDL_DestroyRenderer};
  std::unique_ptr<SDL_Texture, decltype(&SDL_DestroyTexture)> texture_{nullptr, SDL_DestroyTexture};
};
#else
class Window {
 public:
  Window(int width, int height) {
    cv::namedWindow(title, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::resizeWindow(title, width, height);
    check_close_ = cv::getWindowProperty(title, cv::WND_PROP_AUTOSIZE) >= 0;
  }
  ~Window() { cv::destroyAllWindows(); }
  void display(const cv::Mat &image) { cv::imshow(title, image); }
  bool poll() {
    const int key = cv::waitKey(1);
    return key != 27 && key != 'q' && key != 'Q' &&
           !(check_close_ && cv::getWindowProperty(title, cv::WND_PROP_AUTOSIZE) < 0);
  }
 private:
  bool check_close_;
};
#endif

}  // namespace

cv::Mat DetectorNode::Preview::render(int width, int height) {
  // Scale only the preview copy, before drawing text or uploading the texture.
  const double ratio = std::min(double(width) / image.cols, double(height) / image.rows);
  if (ratio >= 1.0) return draw_with_fps(image, result, fps);
  const cv::Size size{std::max(1, cvRound(image.cols * ratio)), std::max(1, cvRound(image.rows * ratio))};
  const float sx = float(size.width) / image.cols, sy = float(size.height) / image.rows;
  const auto scale = [sx, sy](const cv::Rect2f &box) {
    return cv::Rect2f{box.x * sx, box.y * sy, box.width * sx, box.height * sy};
  };
  if (result.detection) result.detection->box = scale(result.detection->box);
  if (result.roi) result.roi = cv::Rect(scale(*result.roi));
  if (result.predicted) {
    result.predicted->x *= sx;
    result.predicted->y *= sy;
  }
  cv::Mat small;
  cv::resize(image, small, size);
  return draw_with_fps(small, result, fps);
}

void DetectorNode::submit_preview(cv::Mat image, ard_mav::Result result, double fps,
                                  std::shared_ptr<const void> owner) {
  {
    std::lock_guard<std::mutex> lock(preview_mutex_);
    preview_ = Preview{std::move(owner), std::move(image), std::move(result), fps};
  }
  preview_ready_.notify_one();
}

std::size_t DetectorNode::run_with_preview(const std::function<void()> &process) {
  if (!show_) {
    process();
    return 0;
  }

  // Keep window events on the main thread. Only the latest preview needs rendering.
  Window window(show_width_, show_height_);
  std::size_t displayed = 0;
  auto worker = std::async(std::launch::async, process);
  try {
    while (rclcpp::ok()) {
      if (!window.poll()) {
        rclcpp::shutdown();
        break;
      }
      std::unique_lock<std::mutex> lock(preview_mutex_);
      if (!preview_ready_.wait_for(lock, std::chrono::milliseconds(10), [this] { return bool(preview_); })) {
        if (worker.wait_for(std::chrono::seconds(0)) == std::future_status::ready) break;
        continue;
      }
      auto current = std::exchange(preview_, std::nullopt);
      lock.unlock();
      window.display(current->render(show_width_, show_height_));
      ++displayed;
    }
  } catch (...) {
    if (rclcpp::ok()) rclcpp::shutdown();
    throw;
  }
  worker.get();
  return displayed;
}

void DetectorNode::run_video_test() {
  if (!test_mode_) throw std::runtime_error("Video test requires test_mode=true");
  const auto requested = declare_parameter<std::string>("decoder", "ffmpeg");
  std::string decoder;
  auto capture = replay::open_video(test_video_, requested, decoder);
  if (!rclcpp::ok()) return;
  RCLCPP_INFO(get_logger(), "Testing video: %s (decoder=%s, unlimited, all frames, preview=%s)",
              test_video_.c_str(), decoder.c_str(), show_ ? "on, Esc/Q to stop" : "off");

  std::size_t frames = 0;
  const auto start = SteadyClock::now();
  const auto displayed = run_with_preview([&] {
    replay::VideoFrames input(capture);
    ProcessingFps fps;
    while (rclcpp::ok()) {
      auto frame = input.next();
      if (!frame) break;
      auto result = tracker_->process(frame->image);
      ++frames;
      if (show_) submit_preview(std::move(frame->image), std::move(result), fps.update());
    }
  });
  const double elapsed = std::chrono::duration<double>(SteadyClock::now() - start).count();
  if (!frames && rclcpp::ok()) throw std::runtime_error("No frames decoded from test_video: " + test_video_.string());
  RCLCPP_INFO(get_logger(), "Video test finished: %zu frames, %.1f average FPS, %.3f s, displayed=%zu",
              frames, frames / elapsed, elapsed, displayed);
}

#ifdef ARD_MAV_VIDEO_TEST_MAIN
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    DetectorNode().run_video_test();
  } catch (const std::exception &error) {
    RCLCPP_FATAL(rclcpp::get_logger("uav_ard_mav"), "%s", error.what());
    status = 1;
  }
  if (rclcpp::ok()) rclcpp::shutdown();
  return status;
}
#endif
