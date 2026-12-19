#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <MvCameraControl.h>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace {

using sensor_msgs::msg::Image;
constexpr char kModel[] = "MV-CB016-10UC-S";
constexpr int kWidth = 1440;
constexpr int kHeight = 1080;

void check_mvs(int result, const std::string &operation) {
  if (result != MV_OK) {
    std::ostringstream message;
    message << operation << " failed (MVS error 0x" << std::hex
            << static_cast<std::uint32_t>(result) << ")";
    throw std::runtime_error(message.str());
  }
}

template<std::size_t N>
std::string device_text(const unsigned char (&field)[N]) {
  const auto *text = reinterpret_cast<const char *>(field);
  return std::string(text, strnlen(text, N));
}

class Camera {
public:
  Camera() { check_mvs(MV_CC_Initialize(), "MV_CC_Initialize"); }
  Camera(const Camera &) = delete;
  Camera &operator=(const Camera &) = delete;

  ~Camera() {
    if (grabbing_) {
      MV_CC_StopGrabbing(handle_);
    }
    if (open_) {
      MV_CC_CloseDevice(handle_);
    }
    if (handle_) {
      MV_CC_DestroyHandle(handle_);
    }
    MV_CC_Finalize();
  }

  std::string open(const std::string &serial) {
    MV_CC_DEVICE_INFO_LIST devices{};
    check_mvs(MV_CC_EnumDevices(MV_USB_DEVICE, &devices), "MV_CC_EnumDevices");
    // MVS can unload its USB transport while its libusb worker is still returning from poll().
    // Keep the already-loaded transport and its dependencies mapped until process exit.
    if (auto *transport = dlopen("libMvUsb3vTL.so", RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE)) {
      dlclose(transport);
    }
    const MV_CC_DEVICE_INFO *selected = nullptr;
    for (unsigned int index = 0; index < devices.nDeviceNum; ++index) {
      const auto *device = devices.pDeviceInfo[index];
      if (!device || device->nTLayerType != MV_USB_DEVICE) {
        continue;
      }
      const auto &usb = device->SpecialInfo.stUsb3VInfo;
      if (device_text(usb.chModelName) != kModel ||
          (!serial.empty() && device_text(usb.chSerialNumber) != serial)) {
        continue;
      }
      if (selected) {
        throw std::runtime_error("Multiple matching cameras. Set the serial_number parameter.");
      }
      selected = device;
    }
    if (!selected) {
      throw std::runtime_error(std::string("No USB ") + kModel + " camera found" +
          (serial.empty() ? "." : " with serial_number '" + serial + "'."));
    }
    const auto selected_serial = device_text(selected->SpecialInfo.stUsb3VInfo.chSerialNumber);
    check_mvs(MV_CC_CreateHandle(&handle_, selected), "MV_CC_CreateHandle");
    check_mvs(MV_CC_OpenDevice(handle_), "MV_CC_OpenDevice");
    open_ = true;
    return selected_serial;
  }

  void start() {
    check_mvs(MV_CC_SetImageNodeNum(handle_, 4), "MV_CC_SetImageNodeNum");
    check_mvs(MV_CC_SetGrabStrategy(handle_, MV_GrabStrategy_LatestImagesOnly),
        "MV_CC_SetGrabStrategy(LatestImagesOnly)");
    check_mvs(MV_CC_StartGrabbing(handle_), "MV_CC_StartGrabbing");
    grabbing_ = true;
  }

  void set_enum(const char *key, const std::string &value) const {
    check_mvs(MV_CC_SetEnumValueByString(handle_, key, value.c_str()),
        std::string("Set ") + key + "=" + value);
  }

  void set_int(const char *key, std::int64_t value) const {
    MVCC_INTVALUE_EX current{};
    check_mvs(MV_CC_GetIntValueEx(handle_, key, &current), std::string("Read ") + key);
    if (current.nCurValue != value) {
      check_mvs(MV_CC_SetIntValueEx(handle_, key, value), std::string("Set ") + key);
    }
  }

  void set_float(const char *key, double value) const {
    MVCC_FLOATVALUE range{};
    check_mvs(MV_CC_GetFloatValue(handle_, key, &range), std::string("Read ") + key);
    if (!std::isfinite(value) || value < range.fMin || value > range.fMax) {
      std::ostringstream message;
      message << key << "=" << value << " is outside the camera range ["
              << range.fMin << ", " << range.fMax << "]";
      throw std::runtime_error(message.str());
    }
    check_mvs(MV_CC_SetFloatValue(handle_, key, static_cast<float>(value)),
        std::string("Set ") + key);
  }

  void *handle() const { return handle_; }

private:
  void *handle_ = nullptr;
  bool open_ = false;
  bool grabbing_ = false;
};

class Frame {
public:
  explicit Frame(void *camera) : camera_(camera) {}
  Frame(const Frame &) = delete;
  Frame &operator=(const Frame &) = delete;

  ~Frame() {
    if (acquired_) {
      MV_CC_FreeImageBuffer(camera_, &frame_);
    }
  }

  bool read(rclcpp::Node &node) {
    const int result = MV_CC_GetImageBuffer(camera_, &frame_, 250);
    if (static_cast<std::uint32_t>(result) == MV_E_NODATA && MV_CC_IsDeviceConnected(camera_)) {
      return false;
    }
    check_mvs(result, "MV_CC_GetImageBuffer");
    acquired_ = true;
    const auto &info = frame_.stFrameInfo;
    if (!frame_.pBufAddr || info.nWidth != kWidth || info.nHeight != kHeight ||
        info.enPixelType != PixelType_Gvsp_BayerRG8 || info.nFrameLen < kWidth * kHeight ||
        info.nLostPacket != 0) {
      RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000,
          "Skipping invalid BayerRG8 frame %u (%ux%u, pixel type 0x%x, %u bytes, %u lost packets)",
          info.nFrameNum, static_cast<unsigned int>(info.nWidth),
          static_cast<unsigned int>(info.nHeight), static_cast<unsigned int>(info.enPixelType),
          info.nFrameLen, info.nLostPacket);
      return false;
    }
    return true;
  }

  cv::Mat bayer_pixels() const {
    return cv::Mat(kHeight, kWidth, CV_8UC1, frame_.pBufAddr);
  }

  void to_bgr_mvs(Image &image) const {
    const auto &info = frame_.stFrameInfo;
    MV_CC_PIXEL_CONVERT_PARAM_EX conversion{};
    conversion.nWidth = info.nWidth;
    conversion.nHeight = info.nHeight;
    conversion.enSrcPixelType = info.enPixelType;
    conversion.pSrcData = frame_.pBufAddr;
    conversion.nSrcDataLen = info.nFrameLen;
    conversion.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
    conversion.pDstBuffer = image.data.data();
    conversion.nDstBufferSize = static_cast<unsigned int>(image.data.size());
    check_mvs(MV_CC_ConvertPixelTypeEx(camera_, &conversion), "MV_CC_ConvertPixelTypeEx");
    if (conversion.nDstLen != image.data.size()) {
      throw std::runtime_error("MVS returned an unexpected BGR8 image size");
    }
  }

private:
  void *camera_;
  MV_FRAME_OUT frame_{};
  bool acquired_ = false;
};

template<typename T>
T startup_parameter(rclcpp::Node &node, const char *name, const T &default_value) {
  rcl_interfaces::msg::ParameterDescriptor descriptor;
  descriptor.read_only = true;
  return node.declare_parameter<T>(name, default_value, descriptor);
}

void configure_camera(Camera &camera, rclcpp::Node &node) {
  const auto adc_bits = startup_parameter<std::int64_t>(node, "adc_bits", 8);
  const auto frame_rate = startup_parameter(node, "frame_rate", 60.0);
  const auto exposure_auto = startup_parameter<std::string>(node, "exposure_auto", "Off");
  const auto exposure_time = startup_parameter(node, "exposure_time_us", 3000.0);
  const auto gain_auto = startup_parameter<std::string>(node, "gain_auto", "Continuous");
  const auto gain = startup_parameter(node, "gain_db", 0.0);
  const auto white_balance = startup_parameter<std::string>(node, "white_balance_auto", "Continuous");

  if (adc_bits != 8 && adc_bits != 12) {
    throw std::runtime_error("adc_bits must be 8 or 12");
  }
  if (!std::isfinite(frame_rate) || frame_rate < 0.0) {
    throw std::runtime_error("frame_rate must be 0.0 (uncapped) or a positive frame rate");
  }

  camera.set_enum("AcquisitionMode", "Continuous");
  camera.set_enum("TriggerMode", "Off");
  camera.set_enum("ADCBitDepth", adc_bits == 8 ? "Bits_8" : "Bits_12");
  camera.set_enum("PixelFormat", "BayerRG8");
  camera.set_int("OffsetX", 0);
  camera.set_int("OffsetY", 0);
  camera.set_int("Width", kWidth);
  camera.set_int("Height", kHeight);

  camera.set_enum("ExposureTimeMode", "Standard");
  camera.set_enum("ExposureAuto", exposure_auto);
  if (exposure_auto == "Off") {
    camera.set_float("ExposureTime", exposure_time);
  }
  camera.set_enum("GainAuto", gain_auto);
  if (gain_auto == "Off") {
    camera.set_float("Gain", gain);
  }
  camera.set_enum("BalanceWhiteAuto", white_balance);

  check_mvs(MV_CC_SetBoolValue(camera.handle(), "AcquisitionFrameRateEnable", frame_rate > 0.0),
      "Set AcquisitionFrameRateEnable");
  if (frame_rate > 0.0) {
    camera.set_float("AcquisitionFrameRate", frame_rate);
  }

  MVCC_FLOATVALUE resulting_rate{};
  check_mvs(MV_CC_GetFloatValue(camera.handle(), "ResultingFrameRate", &resulting_rate),
      "Read ResultingFrameRate");
  RCLCPP_INFO(node.get_logger(), "ADC %lld-bit, frame_rate %.2f (0 = uncapped), camera reports %.2f fps",
      static_cast<long long>(adc_bits), frame_rate, resulting_rate.fCurValue);
}

Image make_image(int width, int height, const std::string &frame_id) {
  Image image;
  image.header.frame_id = frame_id;
  image.width = width;
  image.height = height;
  image.encoding = sensor_msgs::image_encodings::BGR8;
  image.is_bigendian = false;
  image.step = width * 3;
  image.data.resize(image.step * height);
  return image;
}

void rotate_bayer_ccw(const cv::Mat &bayer, cv::Mat &portrait, int stripes) {
  // Independent source columns become disjoint destination rows in reverse order.
  cv::parallel_for_(cv::Range(0, stripes), [&](const cv::Range &range) {
    const int first = bayer.cols * range.start / stripes;
    const int last = bayer.cols * range.end / stripes;
    auto portrait_rows = portrait.rowRange(bayer.cols - last, bayer.cols - first);
    cv::rotate(bayer.colRange(first, last), portrait_rows, cv::ROTATE_90_COUNTERCLOCKWISE);
  }, stripes);
}

void run_camera(const rclcpp::Node::SharedPtr &node) {
  const auto bayer_conversion = startup_parameter<std::string>(*node, "bayer_conversion", "opencv");
  if (bayer_conversion != "opencv" && bayer_conversion != "mvs") {
    throw std::runtime_error("bayer_conversion must be 'opencv' or 'mvs'");
  }
  const bool use_mvs = bayer_conversion == "mvs";
  const int rotation_stripes = std::clamp(cv::getNumThreads(), 1, 4);
  if (!use_mvs) {
    cv::setNumThreads(rotation_stripes);
  }
  Camera camera;
  const auto serial = camera.open(startup_parameter<std::string>(*node, "serial_number", ""));
  RCLCPP_INFO(node->get_logger(), "Opened %s (serial %s)", kModel, serial.c_str());
  configure_camera(camera, *node);

  const auto qos = rclcpp::QoS(1).reliable();
  const auto raw_publisher = node->create_publisher<Image>("camera/image_raw", qos);
  const auto portrait_publisher = node->create_publisher<Image>("camera/image", qos);
  // publish(const Image &) consumes the message before returning, so these buffers can be reused.
  auto raw = make_image(kWidth, kHeight, "hikrobot_camera_raw_optical_frame");
  auto portrait = make_image(kHeight, kWidth, "hikrobot_camera_optical_frame");
  cv::Mat raw_pixels(kHeight, kWidth, CV_8UC3, raw.data.data(), raw.step);
  cv::Mat portrait_pixels(kWidth, kHeight, CV_8UC3, portrait.data.data(), portrait.step);
  cv::Mat portrait_bayer(kWidth, kHeight, CV_8UC1);

  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  camera.start();
  RCLCPP_INFO(node->get_logger(), "Streaming %s and %s (Bayer conversion: %s)",
      raw_publisher->get_topic_name(), portrait_publisher->get_topic_name(), bayer_conversion.c_str());

  while (rclcpp::ok()) {
    executor.spin_some();
    const bool publish_raw = raw_publisher->get_subscription_count() > 0;
    const bool publish_portrait = portrait_publisher->get_subscription_count() > 0;
    {
      Frame frame(camera.handle());
      if (!frame.read(*node) || (!publish_raw && !publish_portrait)) {
        continue;
      }
      raw.header.stamp = node->now();
      const auto bayer = frame.bayer_pixels();
      if (use_mvs) {
        frame.to_bgr_mvs(raw);
      } else {
        if (publish_raw) {
          cv::demosaicing(bayer, raw_pixels, cv::COLOR_BayerRGGB2BGR);
        }
        if (publish_portrait) {
          // Rotating the even-width RGGB mosaic CCW makes its new top-left pattern GBRG.
          rotate_bayer_ccw(bayer, portrait_bayer, rotation_stripes);
          cv::demosaicing(portrait_bayer, portrait_pixels, cv::COLOR_BayerGBRG2BGR);
        }
      }
    }

    if (publish_portrait) {
      portrait.header.stamp = raw.header.stamp;
      if (use_mvs) {
        cv::rotate(raw_pixels, portrait_pixels, cv::ROTATE_90_COUNTERCLOCKWISE);
      }
      portrait_publisher->publish(portrait);
    }
    if (publish_raw) {
      raw_publisher->publish(raw);
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const auto config = std::filesystem::path(
        ament_index_cpp::get_package_share_directory("hikrobot_camera")) / "config";
    // Reserve room for several 4.67 MB frames in this publisher's Fast DDS
    // segment. Respect explicit profiles, including the working directory XML.
    if (!std::getenv("FASTRTPS_DEFAULT_PROFILES_FILE") && !std::getenv("FASTDDS_DEFAULT_PROFILES_FILE") &&
        !std::getenv("SKIP_DEFAULT_XML") && !std::filesystem::exists("DEFAULT_FASTRTPS_PROFILES.xml") &&
        !std::filesystem::exists("DEFAULT_FASTDDS_PROFILES.xml")) {
      const auto profile = config / "fastdds_camera.xml";
      if (std::filesystem::is_regular_file(profile)) {
        setenv("FASTRTPS_DEFAULT_PROFILES_FILE", profile.c_str(), 0);
      }
    }

    // Load defaults before user arguments so ROS gives later -p options priority.
    const auto yaml = config / "camera.yaml";
    std::vector<const char *> args;
    args.reserve(argc + 4);
    args.push_back(argv[0]);
    const bool use_default = std::find(argv + 1, argv + argc, std::string("--params-file")) == argv + argc;
    if (use_default) {
      args.insert(args.end(), {"--ros-args", "--params-file", yaml.c_str(), "--"});
    }
    args.insert(args.end(), argv + 1, argv + argc);
    rclcpp::init(static_cast<int>(args.size()), args.data());
    auto node = std::make_shared<rclcpp::Node>("hikrobot_camera");
    if (use_default) {
      RCLCPP_INFO(node->get_logger(), "Loaded camera defaults from %s", yaml.c_str());
    }
    run_camera(node);
  } catch (const std::exception &error) {
    RCLCPP_ERROR(rclcpp::get_logger("hikrobot_camera"), "%s", error.what());
    if (rclcpp::ok()) rclcpp::shutdown();
    return 1;
  }
  if (rclcpp::ok()) rclcpp::shutdown();
  return 0;
}
