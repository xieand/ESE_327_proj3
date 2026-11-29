#include "fnn.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ml {
namespace {

void initialize_weights(std::vector<float>& weights, double bound, Rng& rng) {
    for (float& weight : weights) {
        weight = static_cast<float>((2.0 * rng.uniform() - 1.0) * bound);
    }
}

}  // namespace

void validate_fnn_options(const FnnOptions& options) {
    if (options.hidden < 1) throw std::invalid_argument("--hidden must be positive");
    if (!(options.learning_rate > 0) || !std::isfinite(options.learning_rate))
        throw std::invalid_argument("--lr must be finite and positive");
    if (options.batch_size < 1) throw std::invalid_argument("--batch-size must be positive");
    if (options.epochs < 1) throw std::invalid_argument("--epochs must be positive");
}

void validate_fnn_training_data(const Dataset& train) {
    if (!train.num_rows() || !train.num_attrs() || !train.num_classes())
        throw std::invalid_argument("FNN training requires rows, features, and class labels");
    if (train.y.size() != train.num_rows())
        throw std::invalid_argument("FNN training requires one target per row");
    for (int32_t target : train.y) {
        if (target < 0 || target >= train.num_classes())
            throw std::invalid_argument("FNN target is outside the class dictionary");
    }
}

FnnTrainingStats train_fnn_batches(size_t rows, const FnnOptions& options, Rng rng, const FnnBatchStep& step,
                                   const std::function<void()>& after_epoch) {
    std::vector<size_t> order(rows);
    std::iota(order.begin(), order.end(), size_t{0});
    FnnTrainingStats stats;
    for (int epoch = 0; epoch < options.epochs; ++epoch) {
        rng.shuffle(order);
        const bool measure_loss = epoch == options.epochs - 1;
        for (size_t start = 0; start < rows;) {
            const int count = static_cast<int>(std::min<size_t>(options.batch_size, rows - start));
            const double loss = step(order.data() + start, count, measure_loss);
            if (measure_loss) stats.last_epoch_loss += loss;
            ++stats.updates;
            start += count;
        }
        if (after_epoch) after_epoch();
    }
    stats.last_epoch_loss /= rows;
    return stats;
}

FnnParameters::FnnParameters(size_t inputs, size_t hidden, size_t classes)
    : input_weights(inputs * hidden), hidden_bias(hidden),
      output_weights(hidden * classes), output_bias(classes) {}

void FnnParameters::clear() {
    std::fill(input_weights.begin(), input_weights.end(), 0.0f);
    std::fill(hidden_bias.begin(), hidden_bias.end(), 0.0f);
    std::fill(output_weights.begin(), output_weights.end(), 0.0f);
    std::fill(output_bias.begin(), output_bias.end(), 0.0f);
}

size_t FnnParameters::count() const {
    return input_weights.size() + hidden_bias.size() + output_weights.size() + output_bias.size();
}

Rng initialize_fnn_parameters(FnnParameters& params, uint64_t seed) {
    const size_t hidden = params.hidden_bias.size();
    const size_t classes = params.output_bias.size();
    const size_t inputs = params.input_weights.size() / hidden;
    Rng init_rng(seed);
    Rng batch_rng(init_rng.next());
    initialize_weights(params.input_weights, std::sqrt(6.0 / inputs), init_rng);
    initialize_weights(params.output_weights, std::sqrt(6.0 / (hidden + classes)), init_rng);
    return batch_rng;
}

}  // namespace ml
