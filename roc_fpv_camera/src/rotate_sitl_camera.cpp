#include <algorithm>
#include <memory>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace {

using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;
constexpr char kPortraitFrame[] = "roc_fpv_camera_optical";

CameraInfo rotate_calibration(const CameraInfo &raw) {
  CameraInfo info = raw;
  // Clockwise pixels: (u, v) -> (height - 1 - v, u).
  const cv::Matx33d optical(0, -1, 0, 1, 0, 0, 0, 0, 1);
  cv::Matx33d pixel = optical;
  pixel(0, 2) = raw.height - 1.0;
  const cv::Matx44d basis(0, 1, 0, 0, -1, 0, 0, 0,
                           0, 0, 1, 0, 0, 0, 0, 1);
  const cv::Matx33d k = pixel * cv::Matx33d(raw.k.data()) * optical.t();
  const cv::Matx33d r = optical * cv::Matx33d(raw.r.data()) * optical.t();
  const cv::Matx34d p = pixel * cv::Matx34d(raw.p.data()) * basis;
  std::copy_n(k.val, info.k.size(), info.k.begin());
  std::copy_n(r.val, info.r.size(), info.r.begin());
  std::copy_n(p.val, info.p.size(), info.p.begin());
  if ((raw.distortion_model == "plumb_bob" || raw.distortion_model == "rational_polynomial") &&
      raw.d.size() >= 4) {
    info.d[2] = raw.d[3];
    info.d[3] = -raw.d[2];
  }
  std::swap(info.width, info.height);
  std::swap(info.binning_x, info.binning_y);
  if (raw.roi.width && raw.roi.height) {
    info.roi.x_offset = raw.height - raw.roi.y_offset - raw.roi.height;
    info.roi.y_offset = raw.roi.x_offset;
    std::swap(info.roi.width, info.roi.height);
  }
  info.header.frame_id = kPortraitFrame;
  return info;
}

class PortraitCamera : public rclcpp::Node {
public:
  PortraitCamera() : Node("roc_fpv_portrait_camera") {
    image_ = create_publisher<Image>("/camera/image", 1);
    info_ = create_publisher<CameraInfo>("/camera/camera_info", 1);
    const auto latest = rclcpp::SensorDataQoS().keep_last(1);
    raw_image_ = create_subscription<Image>("/roc_fpv/camera/image_raw", latest,
        [this](Image::ConstSharedPtr raw) { publish_portrait(raw); });
    raw_info_ = create_subscription<CameraInfo>("/roc_fpv/camera/camera_info_raw", latest,
        [this](CameraInfo::ConstSharedPtr raw) {
          calibration_ = rotate_calibration(*raw);
          source_calibration_ = std::move(raw);
        });
  }

private:
  void publish_portrait(const Image::ConstSharedPtr &raw) {
    if (!source_calibration_ || raw->width != source_calibration_->width ||
        raw->height != source_calibration_->height ||
        raw->header.frame_id != source_calibration_->header.frame_id) {
      return;
    }
    try {
      const auto original = cv_bridge::toCvShare(raw);
      cv::rotate(original->image, rotated_, cv::ROTATE_90_CLOCKWISE);
      calibration_.header.stamp = raw->header.stamp;
      const cv_bridge::CvImage output(calibration_.header, raw->encoding, rotated_);
      auto image = std::make_unique<Image>();
      output.toImageMsg(*image);
      info_->publish(calibration_);
      image_->publish(std::move(image));
    } catch (const std::exception &error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Could not rotate image: %s", error.what());
    }
  }

  rclcpp::Publisher<Image>::SharedPtr image_;
  rclcpp::Publisher<CameraInfo>::SharedPtr info_;
  rclcpp::Subscription<Image>::SharedPtr raw_image_;
  rclcpp::Subscription<CameraInfo>::SharedPtr raw_info_;
  CameraInfo::ConstSharedPtr source_calibration_;
  CameraInfo calibration_;
  cv::Mat rotated_;
};

}  // namespace

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PortraitCamera>());
  rclcpp::shutdown();
  return 0;
}
