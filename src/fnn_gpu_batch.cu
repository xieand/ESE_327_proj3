#include "fnn_gpu_batch.h"
#include "fnn.h"

#ifndef FNN_CUDA_EMULATION
#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ml {
namespace fnn_gpu_detail {

#if defined(FNN_CUDA_EMULATION)
#define FNN_GPU_KERNEL
#define FNN_GPU_DEVICE
#define FNN_GPU_LOOP(index, count) for (size_t index = 0; index < (count); ++index)
#define FNN_GPU_LAUNCH(kernel, count, ...) kernel(count, __VA_ARGS__)
#else
void check_cuda(cudaError_t status, const char* action) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
}

void check_blas(cublasStatus_t status, const char* action) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(action) + " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

constexpr unsigned threads_per_block = 256;

unsigned blocks_for(size_t count) {
    return static_cast<unsigned>(std::min<size_t>(65535, 1 + (count - 1) / threads_per_block));
}

#define FNN_GPU_KERNEL __global__
#define FNN_GPU_DEVICE __device__
#define FNN_GPU_LOOP(index, count)                                                                    \
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < (count);   \
         index += static_cast<size_t>(gridDim.x) * blockDim.x)
#define FNN_GPU_LAUNCH(kernel, count, ...)                                     \
    do {                                                                      \
        kernel<<<blocks_for(count), threads_per_block>>>(count, __VA_ARGS__); \
        check_cuda(cudaGetLastError(), #kernel);                                \
    } while (false)
#endif

template <typename T>
class Buffer {
public:
    Buffer(size_t count, FnnDeviceMemory& memory) : count_(count), memory_(memory) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::length_error("CUDA buffer size overflow");
        }
        const size_t bytes = count * sizeof(T);
#ifdef FNN_CUDA_EMULATION
        (void)bytes;
        data_ = new T[count];
#else
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&data_), bytes), "allocate CUDA batch buffer");
        memory_.current_bytes += bytes;
        memory_.peak_bytes = std::max(memory_.peak_bytes, memory_.current_bytes);
#endif
    }

    ~Buffer() {
#ifdef FNN_CUDA_EMULATION
        delete[] data_;
#else
        cudaFree(data_);
        memory_.current_bytes -= count_ * sizeof(T);
#endif
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return count_; }

    void upload(const T* source, size_t count) {
#ifdef FNN_CUDA_EMULATION
        std::copy_n(source, count, data_);
#else
        check_cuda(cudaMemcpy(data_, source, count * sizeof(T), cudaMemcpyHostToDevice),
                   "copy CUDA batch input");
#endif
    }

    void download(T* destination, size_t count) const {
#ifdef FNN_CUDA_EMULATION
        std::copy_n(data_, count, destination);
#else
        check_cuda(cudaMemcpy(destination, data_, count * sizeof(T), cudaMemcpyDeviceToHost),
                   "copy CUDA batch output");
#endif
    }

private:
    T* data_ = nullptr;
    size_t count_;
    FnnDeviceMemory& memory_;
};

enum class Transpose { no, yes };

class Blas {
public:
#ifndef FNN_CUDA_EMULATION
    Blas() {
        check_blas(cublasCreate(&handle_), "create cuBLAS handle");
#if CUDART_VERSION >= 11000
        // Use FP32 arithmetic without TF32 for CPU/CUDA comparisons.
        const auto status = cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH);
        if (status != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handle_);
            check_blas(status, "set cuBLAS FP32 math mode");
        }
#endif
    }

    ~Blas() { cublasDestroy(handle_); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
#endif

    // A row-major product C = A * B is the column-major product C^T = B^T * A^T.
    void multiply(Transpose a_op, Transpose b_op, int rows, int cols, int inner,
                  const float* a, const float* b, float* result) const {
        const int a_stride = a_op == Transpose::no ? inner : rows;
        const int b_stride = b_op == Transpose::no ? cols : inner;
        column_product(b_op, a_op, cols, rows, inner, b, b_stride, a, a_stride, result);
    }

private:
    void column_product(Transpose a_op, Transpose b_op, int rows, int cols, int inner,
                        const float* a, int lda, const float* b, int ldb, float* result) const {
#ifdef FNN_CUDA_EMULATION
        // Run the same transpose and leading-dimension choices as cuBLAS.
        for (int col = 0; col < cols; ++col) {
            for (int row = 0; row < rows; ++row) {
                float sum = 0.0f;
                for (int i = 0; i < inner; ++i) {
                    const size_t a_index = a_op == Transpose::no
                        ? static_cast<size_t>(i) * lda + row
                        : static_cast<size_t>(row) * lda + i;
                    const size_t b_index = b_op == Transpose::no
                        ? static_cast<size_t>(col) * ldb + i
                        : static_cast<size_t>(i) * ldb + col;
                    sum += a[a_index] * b[b_index];
                }
                result[static_cast<size_t>(col) * rows + row] = sum;
            }
        }
#else
        constexpr float one = 1.0f;
        constexpr float zero = 0.0f;
        const auto a_flag = a_op == Transpose::no ? CUBLAS_OP_N : CUBLAS_OP_T;
        const auto b_flag = b_op == Transpose::no ? CUBLAS_OP_N : CUBLAS_OP_T;
        check_blas(cublasSgemm(handle_, a_flag, b_flag, rows, cols, inner,
                              &one, a, lda, b, ldb, &zero, result, rows), "cuBLAS SGEMM");
#endif
    }

#ifndef FNN_CUDA_EMULATION
    cublasHandle_t handle_{};
#endif
};

constexpr unsigned invalid_logit = 1;
constexpr unsigned invalid_target = 2;
constexpr unsigned invalid_update = 4;

FNN_GPU_DEVICE void flag_error(unsigned* status, unsigned flag) {
#ifdef FNN_CUDA_EMULATION
    *status |= flag;
#else
    atomicOr(status, flag);
#endif
}

FNN_GPU_DEVICE bool finite_value(double value) {
#ifdef FNN_CUDA_EMULATION
    return std::isfinite(value);
#else
    return isfinite(value);
#endif
}

FNN_GPU_KERNEL void add_bias_relu(size_t count, int width, const float* bias, float* hidden) {
    FNN_GPU_LOOP(i, count) {
        const float activation = hidden[i] + bias[i % width];
        hidden[i] = activation < 0.0f ? 0.0f : activation;
    }
}

FNN_GPU_KERNEL void add_output_bias(size_t count, int classes, const float* bias,
                                    float* logits, unsigned* status) {
    FNN_GPU_LOOP(i, count) {
        const float value = logits[i] + bias[i % classes];
        logits[i] = value;
        if (!finite_value(value)) flag_error(status, invalid_logit);
    }
}

FNN_GPU_KERNEL void softmax_delta(size_t rows, int classes, const float* logits,
                                  const int32_t* labels, float* delta, double* losses,
                                  unsigned* status) {
    FNN_GPU_LOOP(row, rows) {
        const size_t offset = row * classes;
        const float* z = logits + offset;
        float* dz = delta + offset;
        int32_t target = labels[row];
        if (target < 0 || target >= classes) {
            flag_error(status, invalid_target);
            target = 0;
        }

        float max_logit = z[0];
        for (int c = 1; c < classes; ++c) {
            if (z[c] > max_logit) max_logit = z[c];
        }

        double sum = 0.0;
        for (int c = 0; c < classes; ++c) {
            dz[c] = expf(z[c] - max_logit);
            sum += dz[c];
        }
        for (int c = 0; c < classes; ++c) {
            dz[c] = static_cast<float>(dz[c] / sum);
        }
        dz[target] -= 1.0f;
        if (losses) {
            losses[row] = log(sum) - (static_cast<double>(z[target]) - max_logit);
        }
    }
}

FNN_GPU_KERNEL void relu_delta(size_t count, const float* hidden, float* delta) {
    FNN_GPU_LOOP(i, count) {
        if (hidden[i] <= 0.0f) delta[i] = 0.0f;
    }
}

FNN_GPU_KERNEL void bias_gradient(size_t width, int rows, const float* delta, float* gradient) {
    FNN_GPU_LOOP(unit, width) {
        float sum = 0.0f;
        for (int row = 0; row < rows; ++row) {
            sum += delta[static_cast<size_t>(row) * width + unit];
        }
        gradient[unit] = sum;
    }
}

FNN_GPU_KERNEL void sgd_update(size_t count, double step, const float* gradient,
                               float* parameters, unsigned* status) {
    FNN_GPU_LOOP(i, count) {
        const double updated = parameters[i] - step * gradient[i];
        if (updated >= -FLT_MAX && updated <= FLT_MAX) {
            parameters[i] = static_cast<float>(updated);
        } else {
            flag_error(status, invalid_update);
        }
    }
}

FNN_GPU_KERNEL void argmax_rows(size_t rows, int classes, const float* logits, int32_t* labels) {
    FNN_GPU_LOOP(row, rows) {
        const float* z = logits + row * classes;
        int32_t best = 0;
        for (int c = 1; c < classes; ++c) {
            if (z[c] > z[best]) best = c;
        }
        labels[row] = best;
    }
}

struct ParameterBuffers {
    Buffer<float> input_weights, hidden_bias, output_weights, output_bias;

    ParameterBuffers(int inputs, int hidden, int classes, FnnDeviceMemory& allocations)
        : input_weights(static_cast<size_t>(inputs) * hidden, allocations),
          hidden_bias(hidden, allocations),
          output_weights(static_cast<size_t>(hidden) * classes, allocations),
          output_bias(classes, allocations) {}

    void upload(const FnnParameters& params) {
        if (input_weights.size() != params.input_weights.size() || hidden_bias.size() != params.hidden_bias.size() ||
            output_weights.size() != params.output_weights.size() || output_bias.size() != params.output_bias.size()) {
            throw std::invalid_argument("CUDA batch parameter shapes differ from the model");
        }
        input_weights.upload(params.input_weights.data(), input_weights.size());
        hidden_bias.upload(params.hidden_bias.data(), hidden_bias.size());
        output_weights.upload(params.output_weights.data(), output_weights.size());
        output_bias.upload(params.output_bias.data(), output_bias.size());
    }

    FnnParameters download(int inputs, int hidden, int classes) const {
        FnnParameters params(inputs, hidden, classes);
        input_weights.download(params.input_weights.data(), input_weights.size());
        hidden_bias.download(params.hidden_bias.data(), hidden_bias.size());
        output_weights.download(params.output_weights.data(), output_weights.size());
        output_bias.download(params.output_bias.data(), output_bias.size());
        return params;
    }
};

}  // namespace fnn_gpu_detail

using namespace fnn_gpu_detail;

struct FnnGpuBatch::Impl {
    int inputs, hidden, classes, capacity;
    int rows = 0;
    bool initialized = false;
    bool gradient_ready = false;
    Blas blas;
    ParameterBuffers weights, gradients;
    Buffer<float> x, activation, z, dz, dh;
    Buffer<int32_t> targets, predictions;
    Buffer<double> losses;
    Buffer<unsigned> status;
    std::vector<double> host_losses;

    Impl(int inputs, int hidden, int classes, int capacity, FnnDeviceMemory& allocations)
        : inputs(inputs), hidden(hidden), classes(classes), capacity(capacity),
          weights(inputs, hidden, classes, allocations), gradients(inputs, hidden, classes, allocations),
          x(static_cast<size_t>(capacity) * inputs, allocations),
          activation(static_cast<size_t>(capacity) * hidden, allocations),
          z(static_cast<size_t>(capacity) * classes, allocations),
          dz(z.size(), allocations),
          dh(activation.size(), allocations),
          targets(capacity, allocations), predictions(capacity, allocations),
          losses(capacity, allocations), status(1, allocations), host_losses(capacity) {
        reset_status();
    }

    void reset_status() {
        const unsigned zero = 0;
        status.upload(&zero, 1);
    }

    void check_status() const {
        unsigned value = 0;
        status.download(&value, 1);
        if (value & invalid_target) throw std::runtime_error("CUDA batch contains an out-of-range target");
        if (value & invalid_logit) throw std::runtime_error("non-finite CUDA FNN logit");
        if (value & invalid_update) throw std::runtime_error("non-finite CUDA FNN parameter update. Try a smaller --lr.");
    }

    void require_forward() const {
        if (rows == 0) throw std::logic_error("forward a CUDA batch first");
    }
};

FnnGpuBatch::FnnGpuBatch(int inputs, int hidden, int classes, int capacity, FnnDeviceMemory& memory) {
    if (inputs <= 0 || hidden <= 0 || classes <= 0 || capacity <= 0) {
        throw std::invalid_argument("CUDA batch dimensions must be positive");
    }
    impl_ = std::make_unique<Impl>(inputs, hidden, classes, capacity, memory);
}

FnnGpuBatch::~FnnGpuBatch() = default;

void FnnGpuBatch::set_parameters(const FnnParameters& parameters) {
    auto& work = *impl_;
    work.initialized = false;
    work.rows = 0;
    work.gradient_ready = false;
    work.weights.upload(parameters);
    work.reset_status();
    work.initialized = true;
}

FnnParameters FnnGpuBatch::parameters() const {
    const auto& work = *impl_;
    if (!work.initialized) throw std::logic_error("set CUDA batch parameters first");
    work.check_status();
    return work.weights.download(work.inputs, work.hidden, work.classes);
}

void FnnGpuBatch::forward(const float* host_dense, int rows) {
    auto& work = *impl_;
    if (!work.initialized) throw std::logic_error("set CUDA batch parameters first");
    if (rows <= 0 || rows > work.capacity) throw std::invalid_argument("CUDA batch row count exceeds capacity");
    work.rows = 0;
    work.gradient_ready = false;
    work.x.upload(host_dense, static_cast<size_t>(rows) * work.inputs);
    work.blas.multiply(Transpose::no, Transpose::no, rows, work.hidden, work.inputs,
                       work.x.data(), work.weights.input_weights.data(), work.activation.data());
    FNN_GPU_LAUNCH(add_bias_relu, static_cast<size_t>(rows) * work.hidden, work.hidden,
                   work.weights.hidden_bias.data(), work.activation.data());
    work.blas.multiply(Transpose::no, Transpose::no, rows, work.classes, work.hidden,
                       work.activation.data(), work.weights.output_weights.data(), work.z.data());
    FNN_GPU_LAUNCH(add_output_bias, static_cast<size_t>(rows) * work.classes, work.classes,
                   work.weights.output_bias.data(), work.z.data(), work.status.data());
    work.rows = rows;
}

double FnnGpuBatch::backward(const int32_t* host_targets, bool measure_loss) {
    auto& work = *impl_;
    work.require_forward();
    work.gradient_ready = false;
    work.targets.upload(host_targets, work.rows);
    FNN_GPU_LAUNCH(softmax_delta, static_cast<size_t>(work.rows), work.classes, work.z.data(),
                   work.targets.data(), work.dz.data(), measure_loss ? work.losses.data() : nullptr,
                   work.status.data());

    // dW2 = H^T dZ, dH = (dZ W2^T) * ReLU'(H), dW1 = X^T dH.
    work.blas.multiply(Transpose::yes, Transpose::no, work.hidden, work.classes, work.rows,
                       work.activation.data(), work.dz.data(), work.gradients.output_weights.data());
    work.blas.multiply(Transpose::no, Transpose::yes, work.rows, work.hidden, work.classes,
                       work.dz.data(), work.weights.output_weights.data(), work.dh.data());
    FNN_GPU_LAUNCH(relu_delta, static_cast<size_t>(work.rows) * work.hidden, work.activation.data(), work.dh.data());
    work.blas.multiply(Transpose::yes, Transpose::no, work.inputs, work.hidden, work.rows,
                       work.x.data(), work.dh.data(), work.gradients.input_weights.data());
    FNN_GPU_LAUNCH(bias_gradient, static_cast<size_t>(work.classes), work.rows, work.dz.data(),
                   work.gradients.output_bias.data());
    FNN_GPU_LAUNCH(bias_gradient, static_cast<size_t>(work.hidden), work.rows, work.dh.data(),
                   work.gradients.hidden_bias.data());
    double loss = 0;
    if (measure_loss) {
        work.losses.download(work.host_losses.data(), work.rows);
        work.check_status();
        loss = std::accumulate(work.host_losses.begin(), work.host_losses.begin() + work.rows, 0.0);
    }
    work.gradient_ready = true;
    return loss;
}

void FnnGpuBatch::apply_gradient(double learning_rate) {
    auto& work = *impl_;
    if (!work.gradient_ready) throw std::logic_error("compute CUDA batch gradients first");
    const double step = learning_rate / work.rows;
    work.rows = 0;
    work.gradient_ready = false;
    const auto update = [&](Buffer<float>& parameters, const Buffer<float>& gradient) {
        FNN_GPU_LAUNCH(sgd_update, parameters.size(), step, gradient.data(),
                       parameters.data(), work.status.data());
    };
    update(work.weights.input_weights, work.gradients.input_weights);
    update(work.weights.hidden_bias, work.gradients.hidden_bias);
    update(work.weights.output_weights, work.gradients.output_weights);
    update(work.weights.output_bias, work.gradients.output_bias);
}

std::vector<float> FnnGpuBatch::logits() const {
    const auto& work = *impl_;
    work.require_forward();
    work.check_status();
    std::vector<float> result(static_cast<size_t>(work.rows) * work.classes);
    work.z.download(result.data(), result.size());
    return result;
}

FnnParameters FnnGpuBatch::gradient() const {
    const auto& work = *impl_;
    if (!work.gradient_ready) throw std::logic_error("compute CUDA batch gradients first");
    work.check_status();
    return work.gradients.download(work.inputs, work.hidden, work.classes);
}

void FnnGpuBatch::predict(int32_t* host_labels) {
    auto& work = *impl_;
    work.require_forward();
    FNN_GPU_LAUNCH(argmax_rows, static_cast<size_t>(work.rows), work.classes, work.z.data(), work.predictions.data());
    work.predictions.download(host_labels, work.rows);
    work.check_status();
}

void FnnGpuBatch::synchronize() const {
#ifndef FNN_CUDA_EMULATION
    check_cuda(cudaDeviceSynchronize(), "synchronize CUDA batch");
#endif
    impl_->check_status();
}

std::string fnn_gpu_device_name() {
#ifdef FNN_CUDA_EMULATION
    return "serial CUDA emulation";
#else
    int device = 0;
    cudaDeviceProp properties{};
    check_cuda(cudaGetDevice(&device), "select current CUDA device");
    check_cuda(cudaGetDeviceProperties(&properties, device), "query CUDA device");
    return properties.name;
#endif
}

#undef FNN_GPU_LAUNCH
#undef FNN_GPU_LOOP
#undef FNN_GPU_KERNEL
#undef FNN_GPU_DEVICE

}  // namespace ml
