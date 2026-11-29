#pragma once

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
    static double softmax_loss_and_delta(std::vector<float>& logits, int32_t target);
    static void accumulate_gradient(const Parameters& params, const int32_t* indices, const float* values,
                                    size_t attributes, const std::vector<float>& hidden,
                                    const std::vector<float>& output_delta, std::vector<float>& hidden_delta,
                                    Parameters& gradient);
    static void apply_batch_gradient(Parameters& params, const Parameters& gradient,
                                     double learning_rate, size_t batch_size);

    FnnOptions options_;
    Encoder encoder_;
    Parameters params_;
    size_t updates_ = 0;
    double last_epoch_loss_ = 0;
};

}  // namespace ml
