#include "fnn_gpu.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "fnn_gpu_batch.h"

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
    void gather(float* dense, int rows, size_t start, const size_t* order = nullptr) const {
        for (int i = 0; i < rows; ++i) {
            float* destination = dense + static_cast<size_t>(i) * features_;
            std::fill_n(destination, features_, 0.0f);
            const size_t row = order ? order[start + i] : start + i;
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

FnnGpu::FnnGpu(FnnOptions options, size_t& peak_device_bytes)
    : options_(options), peak_device_bytes_(peak_device_bytes) {
    validate_fnn_options(options);
}

FnnGpu::~FnnGpu() = default;

void FnnGpu::fit(const Dataset& train) {
    const size_t rows = train.num_rows();
    const int classes = train.num_classes();
    if (rows == 0 || train.num_attrs() == 0 || classes == 0)
        throw std::invalid_argument("FNN training requires rows, features, and class labels");

    Encoder encoder;
    encoder.fit(train);
    const int inputs = encoder.num_features();
    const EncodedInput encoded(encoder, train);
    const int capacity = static_cast<int>(std::min(rows, static_cast<size_t>(options_.batch_size)));
    auto batch = std::make_unique<FnnGpuBatch>(inputs, options_.hidden, classes, capacity, peak_device_bytes_);
    size_t parameters = 0;
    Rng batch_rng = [&] {
        FnnParameters initial(inputs, options_.hidden, classes);
        Rng rng = initialize_fnn_parameters(initial, options_.seed);
        batch->set_parameters(initial);
        parameters = initial.count();
        return rng;
    }();

    std::vector<size_t> order(rows);
    std::iota(order.begin(), order.end(), size_t{0});
    std::vector<float> dense(static_cast<size_t>(capacity) * inputs);
    std::vector<int32_t> targets(capacity);
    size_t updates = 0;
    double final_epoch_loss = 0;
    for (int epoch = 0; epoch < options_.epochs; ++epoch) {
        batch_rng.shuffle(order);
        const bool measure_loss = epoch == options_.epochs - 1;
        for (size_t start = 0; start < rows;) {
            const int count = static_cast<int>(std::min(rows - start, static_cast<size_t>(capacity)));
            encoded.gather(dense.data(), count, start, order.data());
            for (int i = 0; i < count; ++i) {
                targets[i] = train.y[order[start + i]];
            }
            batch->forward(dense.data(), count);
            final_epoch_loss += batch->backward(targets.data(), measure_loss);
            batch->apply_gradient(options_.learning_rate);
            ++updates;
            start += count;
        }
    }
    batch->synchronize();

    encoder_ = std::move(encoder);
    batch_ = std::move(batch);
    capacity_ = capacity;
    parameters_ = parameters;
    updates_ = updates;
    last_epoch_loss_ = final_epoch_loss / rows;
}

std::vector<int32_t> FnnGpu::predict(const Dataset& test) {
    if (!batch_) throw std::logic_error("fit the FNN before predicting");
    const EncodedInput encoded(encoder_, test);
    std::vector<int32_t> labels(test.num_rows());
    std::vector<float> dense(static_cast<size_t>(capacity_) * encoder_.num_features());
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
            {"updates", static_cast<double>(updates_)}, {"last_epoch_loss", last_epoch_loss_}};
}

}  // namespace ml
