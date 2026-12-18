#pragma once

#include <climits>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace camera {
using sensor_msgs::msg::Image;

// Keep the CUDA OpenCV process independent of cv_bridge's system OpenCV.
// The caller retains the message while a BGR8 view is in use.
inline cv::Mat as_bgr8(const Image &image) {
  namespace enc = sensor_msgs::image_encodings;
  const auto &e = image.encoding;
  int conversion = -1;
  // The Bayer conversions use OpenCV's legacy two-letter enum names.
  if (e == enc::RGB8 || e == enc::RGB16) conversion = cv::COLOR_RGB2BGR;
  else if (e == enc::RGBA8 || e == enc::RGBA16) conversion = cv::COLOR_RGBA2BGR;
  else if (e == enc::BGRA8 || e == enc::BGRA16) conversion = cv::COLOR_BGRA2BGR;
  else if (enc::isMono(e)) conversion = cv::COLOR_GRAY2BGR;
  else if (e == enc::BAYER_RGGB8 || e == enc::BAYER_RGGB16) conversion = cv::COLOR_BayerBG2BGR;
  else if (e == enc::BAYER_BGGR8 || e == enc::BAYER_BGGR16) conversion = cv::COLOR_BayerRG2BGR;
  else if (e == enc::BAYER_GBRG8 || e == enc::BAYER_GBRG16) conversion = cv::COLOR_BayerGR2BGR;
  else if (e == enc::BAYER_GRBG8 || e == enc::BAYER_GRBG16) conversion = cv::COLOR_BayerGB2BGR;
  else if (e == enc::YUV422) conversion = cv::COLOR_YUV2BGR_UYVY;
  else if (e == enc::YUV422_YUY2) conversion = cv::COLOR_YUV2BGR_YUY2;
  else if (e != enc::BGR8 && e != enc::BGR16) throw std::invalid_argument("Unsupported image encoding: " + e);

  const int channels = enc::numChannels(e);
  const bool wide = enc::bitDepth(e) == 16;
  const int type = CV_MAKETYPE(wide ? CV_16U : CV_8U, channels);
  if (!image.width || !image.height || image.width > INT_MAX || image.height > INT_MAX ||
      image.step < size_t(image.width) * CV_ELEM_SIZE(type) ||
      image.data.size() != size_t(image.step) * image.height || (channels == 2 && image.width % 2))
    throw std::invalid_argument("Invalid image dimensions, step or data size");

  cv::Mat source(image.height, image.width, type, const_cast<uint8_t *>(image.data.data()), image.step);
  if (wide && bool(image.is_bigendian) != (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)) {
    source = source.clone();
    for (size_t i = 0; i < source.total() * source.elemSize(); i += 2)
      std::swap(source.data[i], source.data[i + 1]);
  }
  cv::Mat bgr;
  if (conversion >= 0) cv::cvtColor(source, bgr, conversion);
  else bgr = source;
  if (wide) bgr.convertTo(bgr, CV_8U, 1.0 / 257.0);
  return bgr;
}

inline std::unique_ptr<Image> debug_image(const std_msgs::msg::Header &header, const cv::Mat &canvas) {
  auto output = std::make_unique<Image>();
  output->header = header;
  output->encoding = sensor_msgs::image_encodings::BGR8;
  output->width = canvas.cols;
  output->height = canvas.rows;
  output->step = canvas.cols * 3;
  output->data.resize(size_t(output->step) * output->height);
  cv::Mat destination(canvas.size(), CV_8UC3, output->data.data());
  canvas.copyTo(destination);
  return output;
}
}  // namespace camera
