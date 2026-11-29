#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ml {

struct FnnParameters;

// Counts explicit device buffers. The tracker must outlive all workspaces using it.
struct FnnDeviceMemory {
    size_t current_bytes = 0;
    size_t peak_bytes = 0;
};

// Owns one model and a reusable workspace for a bounded number of dense rows.
class FnnGpuBatch {
public:
    FnnGpuBatch(int inputs, int hidden, int classes, int capacity, FnnDeviceMemory& memory);
    ~FnnGpuBatch();

    void set_parameters(const FnnParameters& parameters);
    FnnParameters parameters() const;

    void forward(const float* host_dense, int rows);
    double backward(const int32_t* host_targets, bool measure_loss);
    // Consumes the gradient. Call forward again before predicting or running backward.
    void apply_gradient(double learning_rate);

    std::vector<float> logits() const;
    FnnParameters gradient() const;
    void predict(int32_t* host_labels);
    void synchronize() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::string fnn_gpu_device_name();

}  // namespace ml
