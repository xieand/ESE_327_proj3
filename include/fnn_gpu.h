#pragma once

#include <memory>

#include "fnn.h"
#include "fnn_gpu_batch.h"

namespace ml {

struct FnnValidationScore {
    size_t correct = 0;
    double mean_loss = 0;
};

class FnnGpu final : public Classifier {
public:
    FnnGpu(FnnOptions options, FnnDeviceMemory& memory);
    ~FnnGpu() override;

    std::string name() const override { return "fnn"; }
    void fit(const Dataset& train) override;
    // Validation rows use the training encoder and the weights after each epoch.
    std::vector<FnnValidationScore> fit_with_validation(const Dataset& train, const Dataset& validation);
    std::vector<int32_t> predict(const Dataset& test) override;
    std::vector<std::pair<std::string, double>> info() const override;

private:
    std::vector<FnnValidationScore> fit_impl(const Dataset& train, const Dataset* validation);
    FnnOptions options_;
    FnnDeviceMemory& memory_;
    Encoder encoder_;
    std::unique_ptr<FnnGpuBatch> batch_;
    int capacity_ = 0;
    size_t parameters_ = 0;
    FnnTrainingStats stats_;
};

}  // namespace ml
