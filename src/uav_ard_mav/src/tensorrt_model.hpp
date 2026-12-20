#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace ard_mav {

class TensorRtModel {
 public:
  TensorRtModel(const std::string &path, int device_id, int imgsz);
  ~TensorRtModel();
  std::vector<float> run(const cv::Mat &blob, double *model_ms);
  std::vector<float> run_image(const cv::Mat &image, const cv::Rect &content, double *model_ms);
  const std::vector<int64_t> &output_shape() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ard_mav
