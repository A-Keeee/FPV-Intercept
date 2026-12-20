#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

#ifndef V6_ENABLE_CUDA_EP
#define V6_ENABLE_CUDA_EP 0
#endif

namespace {
struct Args {
    std::string model;
    std::string provider{"cuda"};
    int device{0};
    int warmup{100};
    int iterations{5000};
    int intra_threads{1};
};

Args parseArgs(int argc, char **argv)
{
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string key(argv[i]);
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + key);
        const std::string value(argv[++i]);
        if (key == "--model") a.model = value;
        else if (key == "--provider") a.provider = value;
        else if (key == "--device") a.device = std::stoi(value);
        else if (key == "--warmup") a.warmup = std::stoi(value);
        else if (key == "--iterations") a.iterations = std::stoi(value);
        else if (key == "--intra-threads") a.intra_threads = std::stoi(value);
        else throw std::runtime_error("Unknown argument: " + key);
    }
    if (a.model.empty()) throw std::runtime_error("--model is required");
    if (a.provider != "cuda" && a.provider != "cpu")
        throw std::runtime_error("--provider must be cuda or cpu");
    if (a.iterations < 1 || a.warmup < 0 || a.device < 0 || a.intra_threads < 1)
        throw std::runtime_error("Invalid benchmark argument");
    return a;
}

double percentile(std::vector<double> values, double q)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const auto idx = std::min(values.size() - 1,
        static_cast<std::size_t>(std::ceil(q * values.size()) - 1.0));
    return values[idx];
}
}  // namespace

int main(int argc, char **argv)
{
    try {
        const Args args = parseArgs(argc, argv);
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "v6_onnx_benchmark");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(args.intra_threads);
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (args.provider == "cuda") {
#if V6_ENABLE_CUDA_EP
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CUDA(options, args.device));
            options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
#else
            throw std::runtime_error("Built without V6_ENABLE_CUDA_EP");
#endif
        }

        Ort::Session session(env, args.model.c_str(), options);
        if (session.GetInputCount() != 2 || session.GetOutputCount() != 2)
            throw std::runtime_error("Expected 2 inputs and 2 outputs");

        Ort::AllocatorWithDefaultOptions allocator;
        auto i0 = session.GetInputNameAllocated(0, allocator);
        auto i1 = session.GetInputNameAllocated(1, allocator);
        auto o0 = session.GetOutputNameAllocated(0, allocator);
        auto o1 = session.GetOutputNameAllocated(1, allocator);
        const char *input_names[] = {i0.get(), i1.get()};
        const char *output_names[] = {o0.get(), o1.get()};
        if (std::string(i0.get()) != "obs" || std::string(i1.get()) != "h_in" ||
            std::string(o0.get()) != "action" || std::string(o1.get()) != "h_out")
            throw std::runtime_error("Unexpected tensor names; expected obs,h_in -> action,h_out");

        const std::array<int64_t, 2> obs_shape{1, 26};
        const std::array<int64_t, 3> hidden_shape{1, 1, 128};
        std::array<float, 26> obs{};
        std::array<float, 128> hidden{};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        auto run_once = [&]() {
            auto obs_tensor = Ort::Value::CreateTensor<float>(
                memory, obs.data(), obs.size(), obs_shape.data(), obs_shape.size());
            auto hidden_tensor = Ort::Value::CreateTensor<float>(
                memory, hidden.data(), hidden.size(), hidden_shape.data(), hidden_shape.size());
            Ort::Value inputs[] = {std::move(obs_tensor), std::move(hidden_tensor)};
            auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, inputs, 2,
                                       output_names, 2);
            if (outputs.size() != 2) throw std::runtime_error("Bad output count");
            const auto action_dims = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
            const auto hidden_dims = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
            if (action_dims != std::vector<int64_t>{1, 4} ||
                hidden_dims != std::vector<int64_t>{1, 1, 128})
                throw std::runtime_error("Output shape mismatch; expected [1,4] and [1,1,128]");
            const float *action = outputs[0].GetTensorData<float>();
            const float *hidden_out = outputs[1].GetTensorData<float>();
            if (!std::isfinite(action[0]) || !std::isfinite(hidden_out[0]))
                throw std::runtime_error("Non-finite output");
            std::memcpy(hidden.data(), hidden_out, hidden.size() * sizeof(float));
        };

        for (int i = 0; i < args.warmup; ++i) run_once();
        hidden.fill(0.0f);

        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(args.iterations));
        const auto total_start = std::chrono::steady_clock::now();
        for (int i = 0; i < args.iterations; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            run_once();
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const auto total_end = std::chrono::steady_clock::now();
        const double total_s = std::chrono::duration<double>(total_end - total_start).count();
        const double mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();

        std::cout << std::fixed << std::setprecision(3)
                  << "provider=" << args.provider << " device=" << args.device
                  << " iterations=" << args.iterations << " warmup=" << args.warmup << '\n'
                  << "throughput_hz=" << (args.iterations / total_s) << '\n'
                  << "latency_ms mean=" << mean_ms
                  << " p50=" << percentile(samples, 0.50)
                  << " p95=" << percentile(samples, 0.95)
                  << " p99=" << percentile(samples, 0.99)
                  << " max=" << *std::max_element(samples.begin(), samples.end()) << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "benchmark error: " << e.what() << '\n';
        return 2;
    }
}
