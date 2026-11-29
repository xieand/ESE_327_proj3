#pragma once

#include <functional>

#include "encode.h"
#include "eval.h"
#include "util.h"

namespace ml {

struct FnnOptions {
    int hidden = 64;
    double learning_rate = 0.05;
    int batch_size = 128;
    int epochs = 20;
    uint64_t seed = 327;
};

// Row-major matrices with shapes inputs x hidden and hidden x classes.
struct FnnParameters {
    std::vector<float> input_weights, hidden_bias;
    std::vector<float> output_weights, output_bias;

    FnnParameters() = default;
    FnnParameters(size_t inputs, size_t hidden, size_t classes);
    void clear();
    size_t count() const;
};

void validate_fnn_options(const FnnOptions& options);
// Initialize weights and return the separate, deterministically seeded batch RNG.
Rng initialize_fnn_parameters(FnnParameters& params, uint64_t seed);

struct FnnTrainingStats {
    size_t updates = 0;
    double last_epoch_loss = 0;
};

// A step updates the model on the supplied row IDs and returns their summed loss
// when requested. Both backends use the same shuffle and final partial batch.
using FnnBatchStep = std::function<double(const size_t* rows, int count, bool measure_loss)>;
FnnTrainingStats train_fnn_batches(size_t rows, const FnnOptions& options, Rng rng, const FnnBatchStep& step,
                                   const std::function<void()>& after_epoch = {});
void validate_fnn_training_data(const Dataset& train);

class FnnCpu final : public Classifier {
public:
    explicit FnnCpu(FnnOptions options);

    std::string name() const override { return "fnn"; }
    void fit(const Dataset& train) override;
    std::vector<int32_t> predict(const Dataset& test) override;
    std::vector<std::pair<std::string, double>> info() const override;

private:
    friend struct FnnMathChecks;
    friend struct FnnTrainingChecks;
    friend struct FnnCudaChecks;

    using Parameters = FnnParameters;

    static void forward(const Parameters& params, const int32_t* indices, const float* values,
                        size_t attributes, std::vector<float>& hidden, std::vector<float>& logits);
    static double softmax_loss_and_delta(std::vector<float>& logits, int32_t target, bool measure_loss = true);
    static void accumulate_gradient(const Parameters& params, const int32_t* indices, const float* values,
                                    size_t attributes, const std::vector<float>& hidden,
                                    const std::vector<float>& output_delta, std::vector<float>& hidden_delta,
                                    Parameters& gradient);
    static void apply_batch_gradient(Parameters& params, const Parameters& gradient,
                                     double learning_rate, size_t batch_size);

    FnnOptions options_;
    Encoder encoder_;
    Parameters params_;
    FnnTrainingStats stats_;
};

}  // namespace ml
