#include "fnn.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "util.h"

namespace ml {
namespace {

void initialize_weights(std::vector<float>& weights, double bound, Rng& rng) {
    for (float& weight : weights) {
        weight = static_cast<float>((2.0 * rng.uniform() - 1.0) * bound);
    }
}

void sgd_update(std::vector<float>& weights, const std::vector<float>& gradient, double step) {
    for (size_t i = 0; i < weights.size(); ++i) {
        const double next = weights[i] - step * gradient[i];
        if (!std::isfinite(next) || std::abs(next) > std::numeric_limits<float>::max()) {
            throw std::runtime_error("non-finite FNN parameter update. Try a smaller --lr.");
        }
        weights[i] = static_cast<float>(next);
    }
}

}  // namespace

FnnCpu::FnnCpu(FnnOptions options) : options_(options) {
    if (options.hidden < 1) throw std::invalid_argument("--hidden must be positive");
    if (!(options.learning_rate > 0) || !std::isfinite(options.learning_rate))
        throw std::invalid_argument("--lr must be finite and positive");
    if (options.batch_size < 1) throw std::invalid_argument("--batch-size must be positive");
    if (options.epochs < 1) throw std::invalid_argument("--epochs must be positive");
}

FnnCpu::Parameters::Parameters(size_t inputs, size_t hidden, size_t classes)
    : input_weights(inputs * hidden), hidden_bias(hidden),
      output_weights(hidden * classes), output_bias(classes) {}

void FnnCpu::Parameters::clear() {
    std::fill(input_weights.begin(), input_weights.end(), 0.0f);
    std::fill(hidden_bias.begin(), hidden_bias.end(), 0.0f);
    std::fill(output_weights.begin(), output_weights.end(), 0.0f);
    std::fill(output_bias.begin(), output_bias.end(), 0.0f);
}

void FnnCpu::forward(const Parameters& params, const int32_t* indices, const float* values,
                     size_t attributes, std::vector<float>& hidden, std::vector<float>& logits) {
    const size_t width = hidden.size();
    const size_t classes = logits.size();
    std::copy(params.hidden_bias.begin(), params.hidden_bias.end(), hidden.begin());
    // Each encoded attribute contributes to a single input feature.
    for (size_t a = 0; a < attributes; ++a) {
        const float* weights = params.input_weights.data() + static_cast<size_t>(indices[a]) * width;
        for (size_t h = 0; h < width; ++h) {
            hidden[h] += values[a] * weights[h];
        }
    }
    for (float& activation : hidden) {
        activation = std::max(activation, 0.0f);
    }

    std::copy(params.output_bias.begin(), params.output_bias.end(), logits.begin());
    for (size_t h = 0; h < width; ++h) {
        const float* weights = params.output_weights.data() + h * classes;
        for (size_t c = 0; c < classes; ++c) {
            logits[c] += hidden[h] * weights[c];
        }
    }
    for (float logit : logits) {
        if (!std::isfinite(logit)) throw std::runtime_error("non-finite FNN logit");
    }
}

// Reuse the logits buffer for dL/d(logits) = softmax(logits) - one_hot(target).
double FnnCpu::softmax_loss_and_delta(std::vector<float>& logits, int32_t target) {
    const float max_logit = *std::max_element(logits.begin(), logits.end());
    const double shifted_target = static_cast<double>(logits[target]) - max_logit;
    double sum = 0;
    for (float& logit : logits) {
        logit = std::exp(logit - max_logit);
        sum += logit;
    }
    for (float& delta : logits) {
        delta = static_cast<float>(delta / sum);
    }
    logits[target] -= 1.0f;
    return std::log(sum) - shifted_target;
}

void FnnCpu::accumulate_gradient(const Parameters& params, const int32_t* indices, const float* values,
                                 size_t attributes, const std::vector<float>& hidden,
                                 const std::vector<float>& output_delta, std::vector<float>& hidden_delta,
                                 Parameters& gradient) {
    const size_t width = hidden.size();
    const size_t classes = output_delta.size();
    for (size_t c = 0; c < classes; ++c) {
        gradient.output_bias[c] += output_delta[c];
    }
    for (size_t h = 0; h < width; ++h) {
        hidden_delta[h] = 0.0f;
        if (hidden[h] <= 0.0f) continue;

        const float* weights = params.output_weights.data() + h * classes;
        float* weight_gradient = gradient.output_weights.data() + h * classes;
        for (size_t c = 0; c < classes; ++c) {
            weight_gradient[c] += hidden[h] * output_delta[c];
            hidden_delta[h] += weights[c] * output_delta[c];
        }
        gradient.hidden_bias[h] += hidden_delta[h];
    }
    for (size_t a = 0; a < attributes; ++a) {
        float* weight_gradient = gradient.input_weights.data() + static_cast<size_t>(indices[a]) * width;
        for (size_t h = 0; h < width; ++h) {
            weight_gradient[h] += values[a] * hidden_delta[h];
        }
    }
}

void FnnCpu::apply_batch_gradient(Parameters& params, const Parameters& gradient,
                                  double learning_rate, size_t batch_size) {
    const double step = learning_rate / batch_size;
    sgd_update(params.input_weights, gradient.input_weights, step);
    sgd_update(params.hidden_bias, gradient.hidden_bias, step);
    sgd_update(params.output_weights, gradient.output_weights, step);
    sgd_update(params.output_bias, gradient.output_bias, step);
}

void FnnCpu::fit(const Dataset& train) {
    const size_t rows = train.num_rows();
    const size_t attributes = train.num_attrs();
    const size_t classes = train.num_classes();
    if (rows == 0 || attributes == 0 || classes == 0)
        throw std::invalid_argument("FNN training requires rows, features, and class labels");

    Encoder encoder;
    encoder.fit(train);
    std::vector<int32_t> indices;
    std::vector<float> values;
    encoder.transform(train, indices, values);

    const size_t inputs = encoder.num_features();
    const size_t width = options_.hidden;
    Parameters params(inputs, width, classes);
    Parameters gradient(inputs, width, classes);
    Rng init_rng(options_.seed);
    Rng batch_rng(init_rng.next());
    initialize_weights(params.input_weights, std::sqrt(6.0 / inputs), init_rng);
    initialize_weights(params.output_weights, std::sqrt(6.0 / (width + classes)), init_rng);

    std::vector<size_t> order(rows);
    std::iota(order.begin(), order.end(), size_t{0});
    std::vector<float> hidden(width), hidden_delta(width), logits(classes);
    size_t updates = 0;
    double epoch_loss = 0;
    for (int epoch = 0; epoch < options_.epochs; ++epoch) {
        batch_rng.shuffle(order);
        epoch_loss = 0;
        for (size_t start = 0; start < rows;) {
            const size_t batch = std::min(static_cast<size_t>(options_.batch_size), rows - start);
            gradient.clear();
            for (size_t i = start; i < start + batch; ++i) {
                const size_t row = order[i];
                const size_t offset = row * attributes;
                forward(params, indices.data() + offset, values.data() + offset, attributes, hidden, logits);
                epoch_loss += softmax_loss_and_delta(logits, train.y[row]);
                accumulate_gradient(params, indices.data() + offset, values.data() + offset,
                                    attributes, hidden, logits, hidden_delta, gradient);
            }

            // Normalize by the rows in this batch, including the final short batch.
            apply_batch_gradient(params, gradient, options_.learning_rate, batch);
            ++updates;
            start += batch;
        }
    }

    encoder_ = std::move(encoder);
    params_ = std::move(params);
    updates_ = updates;
    last_epoch_loss_ = epoch_loss / rows;
}

std::vector<int32_t> FnnCpu::predict(const Dataset& test) {
    if (params_.output_bias.empty()) throw std::logic_error("fit the FNN before predicting");

    std::vector<int32_t> indices;
    std::vector<float> values;
    encoder_.transform(test, indices, values);
    std::vector<float> hidden(params_.hidden_bias.size()), logits(params_.output_bias.size());
    std::vector<int32_t> labels(test.num_rows());
    const size_t attributes = test.num_attrs();
    for (size_t row = 0; row < labels.size(); ++row) {
        const size_t offset = row * attributes;
        forward(params_, indices.data() + offset, values.data() + offset, attributes, hidden, logits);
        // Softmax preserves the ordering, so the largest logit gives the class.
        labels[row] = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    return labels;
}

std::vector<std::pair<std::string, double>> FnnCpu::info() const {
    const size_t parameters = params_.input_weights.size() + params_.hidden_bias.size() +
                              params_.output_weights.size() + params_.output_bias.size();
    return {{"features", encoder_.num_features()}, {"parameters", static_cast<double>(parameters)},
            {"updates", static_cast<double>(updates_)}, {"last_epoch_loss", last_epoch_loss_}};
}

}  // namespace ml
