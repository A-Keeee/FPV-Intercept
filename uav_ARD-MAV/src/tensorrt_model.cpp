#include "tensorrt_model.hpp"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <type_traits>

#ifdef ARD_MAV_OPENCV_CUDA
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp>
#endif

namespace ard_mav {
namespace {

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct Logger : nvinfer1::ILogger {
  void log(Severity severity, const char *message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "TensorRT: " << message << '\n';
  }
};

struct CudaDeleter {
  void operator()(void *p) const { cudaFree(p); }
  void operator()(cudaStream_t p) const { cudaStreamDestroy(p); }
  void operator()(cudaEvent_t p) const { cudaEventDestroy(p); }
  void operator()(cudaGraphExec_t p) const { cudaGraphExecDestroy(p); }
};

std::vector<char> read_engine(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto length = file.tellg();
  if (length <= 0) throw std::runtime_error("Cannot read TensorRT engine: " + path);
  std::vector<char> bytes(static_cast<size_t>(length));
  file.seekg(0);
  if (!file.read(bytes.data(), length)) throw std::runtime_error("Cannot read TensorRT engine: " + path);
  return bytes;
}

}  // namespace

struct TensorRtModel::Impl {
  Logger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  std::unique_ptr<std::remove_pointer_t<cudaStream_t>, CudaDeleter> stream;
  std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, CudaDeleter> start, finish;
  std::unique_ptr<void, CudaDeleter> input, output;
  std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, CudaDeleter> graph;
  bool capture_attempted = false;
  std::vector<int64_t> shape;
  int device_id = 0, imgsz = 0;
  size_t output_elements = 0;
#ifdef ARD_MAV_OPENCV_CUDA
  cv::cuda::GpuMat source, padded, scaled;
#endif

  // The engine shape and device bindings stay fixed across ROI changes.
  // Capture only inference, after the first synchronized warmup. Keep the
  // normal enqueue path for engines with operations that cannot be captured.
  void capture_inference() {
    capture_attempted = true;
    cudaGraph_t captured = nullptr;
    cudaGraphExec_t executable = nullptr;
    auto status = cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
      const bool enqueued = context->enqueueV3(stream.get());
      status = cudaStreamEndCapture(stream.get(), &captured);
      if (enqueued && status == cudaSuccess && captured) {
        status = cudaGraphInstantiateWithFlags(&executable, captured, 0);
        if (status == cudaSuccess) graph.reset(executable);
      }
      if (captured) cudaGraphDestroy(captured);
    }
    if (!graph) {
      std::cerr << "TensorRT CUDA graph unavailable, using enqueueV3: "
                << (status == cudaSuccess ? "capture rejected" : cudaGetErrorString(status)) << '\n';
      cudaGetLastError();
    }
  }

  std::vector<float> infer(double *model_ms) {
    if (model_ms) check_cuda(cudaEventRecord(start.get(), stream.get()), "Start TensorRT timing");
    if (graph)
      check_cuda(cudaGraphLaunch(graph.get(), stream.get()), "Launch TensorRT graph");
    else if (!context->enqueueV3(stream.get()))
      throw std::runtime_error("TensorRT enqueueV3 failed");
    if (model_ms) check_cuda(cudaEventRecord(finish.get(), stream.get()), "End TensorRT timing");
    std::vector<float> values(output_elements);
    check_cuda(cudaMemcpyAsync(values.data(), output.get(), values.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream.get()), "Copy TensorRT output");
    check_cuda(cudaStreamSynchronize(stream.get()), "Wait for TensorRT output");
    if (!capture_attempted) capture_inference();
    if (model_ms) {
      float ms;
      check_cuda(cudaEventElapsedTime(&ms, start.get(), finish.get()), "Read TensorRT timing");
      *model_ms = ms;
    }
    return values;
  }
};

TensorRtModel::TensorRtModel(const std::string &path, int device_id, int imgsz) : impl_(std::make_unique<Impl>()) {
  auto &m = *impl_;
  m.device_id = device_id;
  m.imgsz = imgsz;
  check_cuda(cudaSetDevice(device_id), "Select CUDA device");
  const auto bytes = read_engine(path);
  m.runtime.reset(nvinfer1::createInferRuntime(m.logger));
  if (!m.runtime) throw std::runtime_error("Cannot create TensorRT runtime");
  m.engine.reset(m.runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
  if (!m.engine || m.engine->getNbIOTensors() != 2)
    throw std::runtime_error("Expected a compatible single-input/single-output TensorRT engine: " + path);

  const char *input_name = nullptr, *output_name = nullptr;
  for (int i = 0; i < m.engine->getNbIOTensors(); ++i) {
    const auto *name = m.engine->getIOTensorName(i);
    if (m.engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||
        m.engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
        m.engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE)
      throw std::runtime_error("Expected linear float32 device tensors: " + path);
    if (m.engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) input_name = name;
    else output_name = name;
  }
  m.context.reset(m.engine->createExecutionContext());
  if (!m.context || !input_name || !output_name ||
      !m.context->setInputShape(input_name, nvinfer1::Dims4{1, 3, imgsz, imgsz}))
    throw std::runtime_error("TensorRT input shape does not match detector: " + path);
  const auto dims = m.context->getTensorShape(output_name);
  if (dims.nbDims != 3 || dims.d[0] != 1 || dims.d[1] <= 0 || dims.d[2] != 6)
    throw std::runtime_error("Expected TensorRT YOLO26 output [1,N,6]: " + path);
  m.shape.assign(dims.d, dims.d + dims.nbDims);
  m.output_elements = size_t(dims.d[1]) * 6;

  cudaStream_t stream;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "Create TensorRT stream");
  m.stream.reset(stream);
  cudaEvent_t event;
  check_cuda(cudaEventCreate(&event), "Create CUDA timing event");
  m.start.reset(event);
  check_cuda(cudaEventCreate(&event), "Create CUDA timing event");
  m.finish.reset(event);
  void *buffer;
  check_cuda(cudaMalloc(&buffer, size_t(imgsz) * imgsz * 3 * sizeof(float)), "Allocate TensorRT input");
  m.input.reset(buffer);
  check_cuda(cudaMalloc(&buffer, m.output_elements * sizeof(float)), "Allocate TensorRT output");
  m.output.reset(buffer);
  if (!m.context->setTensorAddress(input_name, m.input.get()) ||
      !m.context->setTensorAddress(output_name, m.output.get()))
    throw std::runtime_error("Cannot bind TensorRT input and output: " + path);
}

TensorRtModel::~TensorRtModel() = default;

const std::vector<int64_t> &TensorRtModel::output_shape() const { return impl_->shape; }

std::vector<float> TensorRtModel::run(const cv::Mat &blob, double *model_ms) {
  auto &m = *impl_;
  if (blob.type() != CV_32F || !blob.isContinuous() || blob.dims != 4 ||
      blob.size[0] != 1 || blob.size[1] != 3 || blob.size[2] != m.imgsz || blob.size[3] != m.imgsz)
    throw std::runtime_error("TensorRT input must match the float32 NCHW engine profile");
  check_cuda(cudaSetDevice(m.device_id), "Select CUDA device for inference");
  check_cuda(cudaMemcpyAsync(m.input.get(), blob.ptr<float>(), blob.total() * sizeof(float),
                            cudaMemcpyHostToDevice, m.stream.get()), "Copy TensorRT input");
  return m.infer(model_ms);
}

std::vector<float> TensorRtModel::run_image(const cv::Mat &image, const cv::Rect &content, double *model_ms) {
#ifdef ARD_MAV_OPENCV_CUDA
  auto &m = *impl_;
  check_cuda(cudaSetDevice(m.device_id), "Select CUDA device for inference");
  auto stream = cv::cuda::StreamAccessor::wrapStream(m.stream.get());
  cv::cuda::ensureSizeIsEnough(image.rows, image.cols, image.type(), m.source);
  m.source.upload(image, stream);
  m.padded.create(m.imgsz, m.imgsz, CV_8UC3);
  if (content.size() != m.padded.size()) m.padded.setTo(cv::Scalar::all(114), stream);
  auto interior = m.padded(content);
  const double sx = double(image.cols) / content.width;
  const double sy = double(image.rows) / content.height;
  // Match the CPU resize's pixel centers. CUDA resize samples from the pixel origin.
  const cv::Matx23d inverse(sx, 0, (sx - 1) * 0.5, 0, sy, (sy - 1) * 0.5);
  cv::cuda::warpAffine(m.source, interior, inverse, content.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                       cv::BORDER_REPLICATE, {}, stream);
  m.padded.convertTo(m.scaled, CV_32F, 1.0 / 255.0, stream);
  auto *rgb = static_cast<float *>(m.input.get());
  const size_t plane = size_t(m.imgsz) * m.imgsz;
  cv::cuda::GpuMat bgr[] = {
      {m.imgsz, m.imgsz, CV_32FC1, rgb + 2 * plane},
      {m.imgsz, m.imgsz, CV_32FC1, rgb + plane},
      {m.imgsz, m.imgsz, CV_32FC1, rgb},
  };
  cv::cuda::split(m.scaled, bgr, stream);
  return m.infer(model_ms);
#else
  (void)image;
  (void)content;
  (void)model_ms;
  throw std::runtime_error("CUDA preprocessing requires -DARD_MAV_OPENCV_CUDA=ON");
#endif
}

}  // namespace ard_mav
