#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "fnn.h"
#include "validation_output.h"

namespace ml {
namespace {

using DenseParameters = std::array<double, 12>;

constexpr DenseParameters initial{
    0.5, -0.5, 0.25, 0.25,   // W1, row-major
    0.25, -0.5,              // b1
    0.5, -0.25, 0.25, 0.75,  // W2, row-major
    0.125, -0.25,            // b2
};
constexpr std::array<const char*, 12> parameter_names{
    "W1[0,0]", "W1[0,1]", "W1[1,0]", "W1[1,1]", "b1[0]", "b1[1]",
    "W2[0,0]", "W2[0,1]", "W2[1,0]", "W2[1,1]", "b2[0]", "b2[1]",
};

struct Sample {
    std::array<float, 2> x;
    int32_t target;
};

constexpr int32_t indices[] = {0, 1};
constexpr Sample worked{{1.0f, 2.0f}, 1};
constexpr std::array<Sample, 2> batch{{worked, {{-1.0f, 0.5f}, 0}}};

double compare(const char* name, double expected, double actual, double tolerance) {
    const double error = std::abs(expected - actual);
    if (validation::verbose) std::printf("  %-12s % .10f % .10f  %.3e\n", name, expected, actual, error);
    if (!(error <= tolerance)) {
        std::fprintf(stderr, "%s expected %.12g, got %.12g (tolerance %.1e)\n", name, expected, actual, tolerance);
        throw std::runtime_error(std::string("FNN math check failed for ") + name);
    }
    return error;
}

// Independent dense forward pass in double precision for these small logits.
// Expanding the two affine layers directly avoids the CPU model's kernels.
double reference_mean_loss(const DenseParameters& theta) {
    const auto& [w00, w01, w10, w11, h0_bias, h1_bias,
                 v00, v01, v10, v11, z0_bias, z1_bias] = theta;
    double total = 0.0;
    for (const auto& sample : batch) {
        const double x0 = sample.x[0];
        const double x1 = sample.x[1];
        const double h0 = std::max(0.0, x0 * w00 + x1 * w10 + h0_bias);
        const double h1 = std::max(0.0, x0 * w01 + x1 * w11 + h1_bias);
        const double z0 = h0 * v00 + h1 * v10 + z0_bias;
        const double z1 = h0 * v01 + h1 * v11 + z1_bias;
        const double target_logit = sample.target == 0 ? z0 : z1;
        total += std::log(std::exp(z0) + std::exp(z1)) - target_logit;
    }
    return total / batch.size();
}

}  // namespace

struct FnnMathChecks {
    using Parameters = FnnCpu::Parameters;

    static Parameters initial_parameters() {
        Parameters params(2, 2, 2);
        params.input_weights.assign(initial.begin(), initial.begin() + 4);
        params.hidden_bias.assign(initial.begin() + 4, initial.begin() + 6);
        params.output_weights.assign(initial.begin() + 6, initial.begin() + 10);
        params.output_bias.assign(initial.begin() + 10, initial.end());
        return params;
    }

    static DenseParameters flatten(const Parameters& params) {
        return {
            params.input_weights[0], params.input_weights[1], params.input_weights[2], params.input_weights[3],
            params.hidden_bias[0], params.hidden_bias[1],
            params.output_weights[0], params.output_weights[1], params.output_weights[2], params.output_weights[3],
            params.output_bias[0], params.output_bias[1],
        };
    }

    static void worked_example() {
        constexpr double learning_rate = 0.125;
        constexpr double tolerance = 2e-7;
        const double exp_margin = std::exp(1.3125);
        const double p = exp_margin / (1.0 + exp_margin);
        const double expected_loss = std::log1p(exp_margin);
        const DenseParameters expected_gradient{
            0.75 * p, 0.0, 1.5 * p, 0.0, 0.75 * p, 0.0,
            1.25 * p, -1.25 * p, 0.0, 0.0, p, -p,
        };
        const DenseParameters expected_update{
            0.5 - 0.09375 * p, -0.5, 0.25 - 0.1875 * p, 0.25, 0.25 - 0.09375 * p, -0.5,
            0.5 - 0.15625 * p, -0.25 + 0.15625 * p, 0.25, 0.75, 0.125 - 0.125 * p, -0.25 + 0.125 * p,
        };

        if (validation::verbose) {
            std::puts("Worked 2 -> 2 -> 2 network");
            std::puts("  x = [1, 2], target class = 1 (zero-based), batch size = 1, learning rate = 0.125.");
            std::puts("  W1 = [[0.5, -0.5], [0.25, 0.25]], b1 = [0.25, -0.5].");
            std::puts("  W2 = [[0.5, -0.25], [0.25, 0.75]], b2 = [0.125, -0.25].");
            std::puts("  x W1 + b1 = [1.25, -0.5], so h = [1.25, 0].");
            std::puts("  z = h W2 + b2 = [0.75, -0.5625].");
            std::puts("  With p = exp(1.3125) / (1 + exp(1.3125)), softmax(z) = [p, 1-p].");
            std::puts("  L = log(1 + exp(1.3125)) and delta2 = [p, -p].");
            std::puts("  ReLU gates the second hidden unit, so delta1 = [0.75p, 0].");
            std::puts("  dW1 = x^T delta1, db1 = delta1, dW2 = h^T delta2, db2 = delta2.");
            std::puts("  Each parameter changes by -0.125 times its gradient.");
            std::printf("  Absolute tolerance = %.0e\n", tolerance);
            std::puts("  Quantity          Expected        Actual       Abs. error");
        }

        Parameters params = initial_parameters();
        Parameters gradient(2, 2, 2);
        std::vector<float> hidden(2), logits(2), hidden_delta(2);
        FnnCpu::forward(params, indices, worked.x.data(), worked.x.size(), hidden, logits);
        compare("h[0]", 1.25, hidden[0], tolerance);
        compare("h[1]", 0.0, hidden[1], tolerance);
        compare("z[0]", 0.75, logits[0], tolerance);
        compare("z[1]", -0.5625, logits[1], tolerance);
        const double actual_loss = FnnCpu::softmax_loss_and_delta(logits, worked.target);
        compare("softmax[0]", p, logits[0], tolerance);
        compare("softmax[1]", 1.0 - p, static_cast<double>(logits[1]) + 1.0, tolerance);
        compare("L", expected_loss, actual_loss, tolerance);
        compare("delta2[0]", p, logits[0], tolerance);
        compare("delta2[1]", -p, logits[1], tolerance);
        FnnCpu::accumulate_gradient(params, indices, worked.x.data(), worked.x.size(),
                                    hidden, logits, hidden_delta, gradient);
        compare("delta1[0]", 0.75 * p, hidden_delta[0], tolerance);
        compare("delta1[1]", 0.0, hidden_delta[1], tolerance);

        if (validation::verbose) std::puts("  Gradient          Expected        Actual       Abs. error");
        const auto actual_gradient = flatten(gradient);
        for (size_t i = 0; i < parameter_names.size(); ++i) {
            compare(parameter_names[i], expected_gradient[i], actual_gradient[i], tolerance);
        }

        if (validation::verbose) std::puts("  Updated param.    Expected        Actual       Abs. error");
        FnnCpu::apply_batch_gradient(params, gradient, learning_rate, 1);
        const auto actual_update = flatten(params);
        for (size_t i = 0; i < parameter_names.size(); ++i) {
            compare(parameter_names[i], expected_update[i], actual_update[i], tolerance);
        }
        std::puts("PASS  Worked 2 -> 2 -> 2 network");
    }

    static void finite_differences() {
        constexpr double step = 1e-5;
        constexpr double tolerance = 2e-6;
        if (validation::verbose) {
            std::puts("\nCentral finite differences for all 12 parameters");
            std::puts("  Same initial parameters as the worked example.");
            std::puts("  Sample 1 has x = [1, 2], target = 1, hidden preactivations = [1.25, -0.5].");
            std::puts("  Sample 2 has x = [-1, 0.5], target = 0, hidden preactivations = [-0.125, 0.125].");
            std::puts("  Each hidden unit is active on one sample. Perturbations stay away from the ReLU kink.");
            std::printf("  Expected = (mean_loss(theta + step) - mean_loss(theta - step)) / (2 step)\n"
                        "  Reference uses double precision. Step = %.0e, absolute tolerance = %.0e.\n", step, tolerance);
            std::puts("  Quantity          Expected        Actual       Abs. error");
        }

        const Parameters params = initial_parameters();
        Parameters gradient(2, 2, 2);
        std::vector<float> hidden(2), logits(2), hidden_delta(2);
        double total_loss = 0.0;
        for (const auto& sample : batch) {
            FnnCpu::forward(params, indices, sample.x.data(), sample.x.size(), hidden, logits);
            total_loss += FnnCpu::softmax_loss_and_delta(logits, sample.target);
            FnnCpu::accumulate_gradient(params, indices, sample.x.data(), sample.x.size(),
                                        hidden, logits, hidden_delta, gradient);
        }
        compare("mean loss", reference_mean_loss(initial), total_loss / batch.size(), tolerance);

        const auto actual_gradient = flatten(gradient);
        double max_error = 0.0;
        for (size_t i = 0; i < initial.size(); ++i) {
            DenseParameters plus = initial;
            DenseParameters minus = initial;
            plus[i] += step;
            minus[i] -= step;
            const double expected = (reference_mean_loss(plus) - reference_mean_loss(minus)) / (2.0 * step);
            const double error = compare(parameter_names[i], expected, actual_gradient[i] / batch.size(), tolerance);
            max_error = std::max(max_error, error);
        }
        std::printf("PASS  Finite differences (12 gradients, max error %.3e)\n", max_error);
    }
};

}  // namespace ml

void check_fnn_math() {
    ml::FnnMathChecks::worked_example();
    ml::FnnMathChecks::finite_differences();
}
