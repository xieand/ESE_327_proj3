#include "fnn_gpu.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ml {
namespace {

class EncodedInput {
public:
    EncodedInput(const Encoder& encoder, const Dataset& data)
        : attributes_(data.num_attrs()), features_(encoder.num_features()) {
        encoder.transform(data, indices_, values_);
    }

    // Expand only the current batch. Categorical columns occupy disjoint ranges
    // of feature IDs, so there is one assignment per encoded attribute.
    void gather(float* dense, int rows, size_t start, const size_t* batch_rows = nullptr) const {
        for (int i = 0; i < rows; ++i) {
            float* destination = dense + static_cast<size_t>(i) * features_;
            std::fill_n(destination, features_, 0.0f);
            const size_t row = batch_rows ? batch_rows[i] : start + i;
            const size_t offset = row * attributes_;
            for (size_t a = 0; a < attributes_; ++a) {
                destination[indices_[offset + a]] = values_[offset + a];
            }
        }
    }

private:
    size_t attributes_, features_;
    std::vector<int32_t> indices_;
    std::vector<float> values_;
};

}  // namespace

FnnGpu::FnnGpu(FnnOptions options, FnnDeviceMemory& memory)
    : options_(options), memory_(memory) {
    validate_fnn_options(options);
}

FnnGpu::~FnnGpu() = default;

void FnnGpu::fit(const Dataset& train) {
    fit_impl(train, nullptr);
}

std::vector<FnnValidationScore> FnnGpu::fit_with_validation(const Dataset& train, const Dataset& validation) {
    validate_fnn_training_data(validation);
    if (train.classes != validation.classes) throw std::invalid_argument("validation class dictionaries differ");
    return fit_impl(train, &validation);
}

std::vector<FnnValidationScore> FnnGpu::fit_impl(const Dataset& train, const Dataset* validation) {
    const size_t rows = train.num_rows();
    const int classes = train.num_classes();
    validate_fnn_training_data(train);

    Encoder encoder;
    encoder.fit(train);
    const int inputs = encoder.num_features();
    const EncodedInput encoded(encoder, train);
    const int capacity = static_cast<int>(std::min(rows, static_cast<size_t>(options_.batch_size)));
    auto batch = std::make_unique<FnnGpuBatch>(inputs, options_.hidden, classes, capacity, memory_);
    size_t parameters = 0;
    Rng batch_rng = [&] {
        FnnParameters initial(inputs, options_.hidden, classes);
        Rng rng = initialize_fnn_parameters(initial, options_.seed);
        batch->set_parameters(initial);
        parameters = initial.count();
        return rng;
    }();

    std::vector<float> dense(static_cast<size_t>(capacity) * inputs);
    std::vector<int32_t> targets(capacity);
    auto step = [&](const size_t* batch_rows, int count, bool measure_loss) {
        encoded.gather(dense.data(), count, 0, batch_rows);
        for (int i = 0; i < count; ++i) targets[i] = train.y[batch_rows[i]];
        batch->forward(dense.data(), count);
        const double loss = batch->backward(targets.data(), measure_loss);
        batch->apply_gradient(options_.learning_rate);
        return loss;
    };
    std::vector<FnnValidationScore> history;
    FnnTrainingStats stats;
    if (validation) {
        const EncodedInput held_out(encoder, *validation);
        auto score_epoch = [&] {
            FnnValidationScore score;
            for (size_t start = 0; start < validation->num_rows();) {
                const int count = static_cast<int>(std::min<size_t>(capacity, validation->num_rows() - start));
                held_out.gather(dense.data(), count, start);
                batch->forward(dense.data(), count);
                const auto logits = batch->logits();
                for (int i = 0; i < count; ++i) {
                    const float* z = logits.data() + static_cast<size_t>(i) * classes;
                    const float* best = std::max_element(z, z + classes);
                    const int target = validation->y[start + i];
                    score.correct += best - z == target;
                    double sum = 0;
                    for (int c = 0; c < classes; ++c) sum += std::exp(static_cast<double>(z[c]) - *best);
                    score.mean_loss += (static_cast<double>(*best) - z[target]) + std::log(sum);
                }
                start += count;
            }
            score.mean_loss /= validation->num_rows();
            history.push_back(score);
        };
        stats = train_fnn_batches(rows, options_, batch_rng, step, score_epoch);
    } else {
        stats = train_fnn_batches(rows, options_, batch_rng, step);
    }
    batch->synchronize();

    encoder_ = std::move(encoder);
    batch_ = std::move(batch);
    capacity_ = capacity;
    parameters_ = parameters;
    stats_ = stats;
    return history;
}

std::vector<int32_t> FnnGpu::predict(const Dataset& test) {
    if (!batch_) throw std::logic_error("fit the FNN before predicting");
    const EncodedInput encoded(encoder_, test);
    std::vector<int32_t> labels(test.num_rows());
    std::vector<float> dense(std::min<size_t>(capacity_, labels.size()) * encoder_.num_features());
    for (size_t start = 0; start < labels.size();) {
        const int count = static_cast<int>(std::min(labels.size() - start, static_cast<size_t>(capacity_)));
        encoded.gather(dense.data(), count, start);
        batch_->forward(dense.data(), count);
        batch_->predict(labels.data() + start);
        start += count;
    }
    return labels;
}

std::vector<std::pair<std::string, double>> FnnGpu::info() const {
    return {{"features", encoder_.num_features()}, {"parameters", static_cast<double>(parameters_)},
            {"updates", static_cast<double>(stats_.updates)}, {"last_epoch_loss", stats_.last_epoch_loss}};
}

}  // namespace ml
