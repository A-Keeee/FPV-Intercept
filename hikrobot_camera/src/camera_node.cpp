#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include <MvCameraControl.h>
#include <opencv2/core.hpp>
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

  bool read() {
    const int result = MV_CC_GetImageBuffer(camera_, &frame_, 250);
    if (static_cast<std::uint32_t>(result) == MV_E_NODATA && MV_CC_IsDeviceConnected(camera_)) {
      return false;
    }
    check_mvs(result, "MV_CC_GetImageBuffer");
    acquired_ = true;
    return true;
  }

  void to_bgr(Image &image) const {
    const auto &info = frame_.stFrameInfo;
    if (!frame_.pBufAddr || info.nWidth != kWidth || info.nHeight != kHeight ||
        info.enPixelType != PixelType_Gvsp_BayerRG8 || info.nFrameLen < kWidth * kHeight) {
      throw std::runtime_error("Camera returned an invalid 1440x1080 BayerRG8 frame");
    }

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
  const auto frame_rate = startup_parameter(node, "frame_rate", 0.0);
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

void run_camera(const rclcpp::Node::SharedPtr &node) {
  Camera camera;
  const auto serial = camera.open(startup_parameter<std::string>(*node, "serial_number", ""));
  RCLCPP_INFO(node->get_logger(), "Opened %s (serial %s)", kModel, serial.c_str());
  configure_camera(camera, *node);

  const auto qos = rclcpp::QoS(1).reliable();
  const auto raw_publisher = node->create_publisher<Image>("camera/image_raw", qos);
  const auto portrait_publisher = node->create_publisher<Image>("camera/image", qos);
  // The standalone node publishes synchronously and reuses these image buffers each frame.
  auto raw = make_image(kWidth, kHeight, "hikrobot_camera_raw_optical_frame");
  auto portrait = make_image(kHeight, kWidth, "hikrobot_camera_optical_frame");
  const cv::Mat raw_pixels(kHeight, kWidth, CV_8UC3, raw.data.data(), raw.step);
  cv::Mat portrait_pixels(kWidth, kHeight, CV_8UC3, portrait.data.data(), portrait.step);

  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  camera.start();
  RCLCPP_INFO(node->get_logger(), "Streaming %s and %s", raw_publisher->get_topic_name(),
      portrait_publisher->get_topic_name());

  while (rclcpp::ok()) {
    executor.spin_some();
    const bool publish_raw = raw_publisher->get_subscription_count() > 0;
    const bool publish_portrait = portrait_publisher->get_subscription_count() > 0;
    {
      Frame frame(camera.handle());
      if (!frame.read() || (!publish_raw && !publish_portrait)) {
        continue;
      }
      raw.header.stamp = node->now();
      frame.to_bgr(raw);
    }

    if (publish_portrait) {
      portrait.header.stamp = raw.header.stamp;
      cv::rotate(raw_pixels, portrait_pixels, cv::ROTATE_90_COUNTERCLOCKWISE);
      portrait_publisher->publish(portrait);
    }
    if (publish_raw) {
      raw_publisher->publish(raw);
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  int exit_code = 0;
  try {
    run_camera(std::make_shared<rclcpp::Node>("hikrobot_camera"));
  } catch (const std::exception &error) {
    if (rclcpp::ok()) {
      RCLCPP_ERROR(rclcpp::get_logger("hikrobot_camera"), "%s", error.what());
      exit_code = 1;
    }
  }
  rclcpp::shutdown();
  return exit_code;
}
