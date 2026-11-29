#pragma once

#include <memory>

#include "fnn.h"

namespace ml {

class FnnGpuBatch;

class FnnGpu final : public Classifier {
public:
    FnnGpu(FnnOptions options, size_t& peak_device_bytes);
    ~FnnGpu() override;

    std::string name() const override { return "fnn"; }
    void fit(const Dataset& train) override;
    std::vector<int32_t> predict(const Dataset& test) override;
    std::vector<std::pair<std::string, double>> info() const override;

private:
    FnnOptions options_;
    size_t& peak_device_bytes_;
    Encoder encoder_;
    std::unique_ptr<FnnGpuBatch> batch_;
    int capacity_ = 0;
    size_t parameters_ = 0;
    size_t updates_ = 0;
    double last_epoch_loss_ = 0;
};

}  // namespace ml
