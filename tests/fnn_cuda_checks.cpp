#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fnn.h"
#include "validation_output.h"
#include "fnn_gpu.h"
#include "fnn_gpu_batch.h"

#ifdef FNN_NATIVE_CUDA_TEST
#include <cuda_runtime_api.h>
#endif

namespace ml {
namespace {

constexpr double abs_tolerance = 3e-6;
constexpr double rel_tolerance = 3e-5;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class Error, class Action>
void require_throws(Action action, const char* message) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

double expect_close(const std::string& name, double expected, double actual) {
    const double error = std::abs(actual - expected);
    const double tolerance = abs_tolerance + rel_tolerance * std::abs(expected);
    if (!std::isfinite(actual) || !(error <= tolerance)) {
        std::fprintf(stderr, "  %s expected %.12g, got %.12g, tolerance %.3e\n",
                     name.c_str(), expected, actual, tolerance);
        throw std::runtime_error(name + " differs from the CPU result");
    }
    return error;
}

double check_vector(const char* name, const std::vector<float>& expected, const std::vector<float>& actual) {
    if (actual.size() != expected.size()) throw std::runtime_error(std::string(name) + " size mismatch");
    double max_error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double error = expect_close(std::string(name) + "[" + std::to_string(i) + "]",
                                          expected[i], actual[i]);
        max_error = std::max(max_error, error);
    }
    return max_error;
}

double check_parameters(const char* name, const FnnParameters& expected, const FnnParameters& actual) {
    const double w1 = check_vector("first-layer weights", expected.input_weights, actual.input_weights);
    const double b1 = check_vector("first-layer biases", expected.hidden_bias, actual.hidden_bias);
    const double w2 = check_vector("second-layer weights", expected.output_weights, actual.output_weights);
    const double b2 = check_vector("second-layer biases", expected.output_bias, actual.output_bias);
    if (validation::verbose) std::printf("  %s max absolute errors (W1, b1, W2, b2) %.3e %.3e %.3e %.3e\n",
                name, w1, b1, w2, b2);
    return std::max({w1, b1, w2, b2});
}

void check_report(const std::vector<std::pair<std::string, double>>& cpu,
                  const std::vector<std::pair<std::string, double>>& gpu) {
    require(gpu.size() == cpu.size(), "fit report size differs");
    for (size_t i = 0; i < cpu.size(); ++i) {
        require(gpu[i].first == cpu[i].first, "fit report field differs");
        expect_close(cpu[i].first, cpu[i].second, gpu[i].second);
        if (validation::verbose) std::printf("  %s CPU %.9g GPU backend %.9g\n", cpu[i].first.c_str(), cpu[i].second, gpu[i].second);
    }
}

}  // namespace

struct FnnCudaChecks {
    static void check_batch(const char* name, FnnGpuBatch& gpu, FnnParameters& cpu, const std::vector<float>& dense,
                            const std::vector<int32_t>& targets, bool measure_loss) {
        constexpr int inputs = 3;
        constexpr int hidden = 4;
        constexpr int classes = 2;
        constexpr double learning_rate = 0.125;
        constexpr int32_t indices[] = {0, 1, 2};
        const int rows = static_cast<int>(targets.size());
        require(dense.size() == targets.size() * inputs, "invalid dense test batch size");
        if (validation::verbose) std::printf("Batch rows %d, shape %d -> %d -> %d\n", rows, inputs, hidden, classes);

        std::vector<float> activation(hidden), logits(classes), hidden_delta(hidden);
        std::vector<float> expected_logits;
        std::vector<int32_t> expected_labels(rows), actual_labels(rows);
        FnnParameters expected_gradient(inputs, hidden, classes);
        double expected_loss = 0;
        size_t active_units = 0;
        for (int row = 0; row < rows; ++row) {
            const float* sample = dense.data() + static_cast<size_t>(row) * inputs;
            FnnCpu::forward(cpu, indices, sample, inputs, activation, logits);
            expected_logits.insert(expected_logits.end(), logits.begin(), logits.end());
            expected_labels[row] = static_cast<int32_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());
            active_units += static_cast<size_t>(
                std::count_if(activation.begin(), activation.end(), [](float value) { return value > 0.0f; }));
            expected_loss += FnnCpu::softmax_loss_and_delta(logits, targets[row]);
            FnnCpu::accumulate_gradient(cpu, indices, sample, inputs, activation, logits,
                                        hidden_delta, expected_gradient);
        }
        require(active_units > 0 && active_units < targets.size() * hidden,
                "test batch must exercise both sides of the ReLU");

        gpu.forward(dense.data(), rows);
        const double logit_error = check_vector("logits", expected_logits, gpu.logits());
        gpu.predict(actual_labels.data());
        require(actual_labels == expected_labels, "batch class predictions differ");
        if (validation::verbose) std::printf("  logits max absolute error %.3e, %d class predictions match\n", logit_error, rows);

        const double actual_loss = gpu.backward(targets.data(), measure_loss);
        if (measure_loss) {
            expect_close("summed cross-entropy", expected_loss, actual_loss);
            if (validation::verbose) std::printf("  summed cross-entropy CPU %.9g GPU backend %.9g\n", expected_loss, actual_loss);
        }
        const double gradient_error = check_parameters("summed gradients", expected_gradient, gpu.gradient());

        FnnCpu::apply_batch_gradient(cpu, expected_gradient, learning_rate, rows);
        gpu.apply_gradient(learning_rate);
        gpu.synchronize();
        check_parameters("updated parameters", cpu, gpu.parameters());
        require_throws<std::logic_error>([&] { gpu.backward(targets.data(), true); },
                                         "backward reused activations after an update");
        require_throws<std::logic_error>([&] { gpu.predict(actual_labels.data()); },
                                         "prediction reused logits after an update");
        std::printf("PASS  %s (max gradient error %.3e)\n", name, gradient_error);
    }

    static void check_batches() {
        FnnDeviceMemory memory;
        FnnParameters cpu(3, 4, 2);
        cpu.input_weights = {0.5f, -0.5f, 0.25f, -0.125f,
                             0.25f, -0.75f, 0.5f, 0.75f,
                             -0.5f, 0.125f, -0.5f, -0.25f};
        cpu.hidden_bias = {0.25f, -0.5f, -0.375f, 0.125f};
        cpu.output_weights = {0.5f, -0.25f, 0.25f, 0.75f,
                              -0.625f, 0.125f, 0.375f, -0.5f};
        cpu.output_bias = {0.125f, -0.25f};
        const FnnParameters initial = cpu;
        FnnGpuBatch gpu(3, 4, 2, 5, memory);
        gpu.set_parameters(cpu);
        check_parameters("uploaded parameters", cpu, gpu.parameters());
        check_batch("Full batch", gpu, cpu, {1.0f, 2.0f, 0.0f,
                               -1.0f, 0.5f, 2.0f,
                               0.5f, -2.0f, 1.0f,
                               0.0f, 0.0f, 0.0f,
                               1.0f, -0.5f, -1.0f}, {1, 0, 1, 0, 0}, true);
        // Keep the capacity of five rows while exercising the actual one-row step.
        check_batch("Partial final batch", gpu, cpu, {0.5f, -1.0f, 0.75f}, {0}, false);

        // A large tied output tests max shifting and first-class tie breaking.
        cpu = initial;
        std::fill(cpu.output_weights.begin(), cpu.output_weights.end(), 0.0f);
        cpu.output_bias = {1000.0f, 1000.0f};
        gpu.set_parameters(cpu);
        check_batch("Tied logits", gpu, cpu, {0.5f, -1.0f, 0.75f}, {1}, true);
#ifdef FNN_NATIVE_CUDA_TEST
        require(memory.peak_bytes > 0, "native CUDA allocation reporting is zero");
#endif
    }

    static void check_classifier() {
        if (validation::verbose) std::puts("Classifier fit and predict with a single epoch and a short final batch");
        Dataset data;
        data.name = "cuda_parity";
        data.attrs = {{"level", true, {}}, {"kind", false, {"red", "blue", "green", "unseen"}}};
        data.class_name = "class";
        data.classes = {"a", "b", "c"};
        data.n = 7;
        data.x = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, std::numeric_limits<float>::quiet_NaN(),
                  0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f, 3.0f};
        data.y = {0, 1, 2, 0, 1, 2, 0};
        const Dataset train = take_rows(data, {0, 1, 2, 3, 4});
        const Dataset test = take_rows(data, {5, 6});

        FnnOptions options;
        options.hidden = 5;
        options.learning_rate = 0.125;
        options.batch_size = 2;
        options.epochs = 1;
        FnnCpu cpu(options);
        FnnDeviceMemory memory;
        FnnGpu gpu(options, memory);
        cpu.fit(train);
        gpu.fit(train);
        require(gpu.predict(train) == cpu.predict(train), "classifier training-row predictions differ");
        require(gpu.predict(test) == cpu.predict(test), "classifier held-out predictions differ");
        if (validation::verbose) std::puts("  5 training-row and 2 held-out class predictions match");
        check_report(cpu.info(), gpu.info());
        const size_t model_bytes = memory.current_bytes;
        const auto expected = cpu.predict(test);
        gpu.fit(train);
        require(memory.current_bytes == model_bytes && memory.peak_bytes == 2 * model_bytes,
                "refit must account for both live workspaces and release the old one");
        Dataset bad = train;
        bad.y.back() = bad.num_classes();
        require_throws<std::invalid_argument>([&] { cpu.fit(bad); }, "CPU fit accepted an invalid target");
        require_throws<std::invalid_argument>([&] { gpu.fit(bad); }, "CUDA fit accepted an invalid target");
        require(cpu.predict(test) == expected && gpu.predict(test) == expected, "failed refit changed predictions");
        options.epochs = 2;
        FnnGpu tuned(options, memory);
        const auto curve = tuned.fit_with_validation(train, test);
        require(curve.size() == 2, "missing validation epoch");
        for (int epoch = 1; epoch <= 2; ++epoch) {
            options.epochs = epoch;
            FnnCpu reference(options);
            reference.fit(train);
            std::vector<int32_t> indices;
            std::vector<float> values;
            reference.encoder_.transform(test, indices, values);
            std::vector<float> hidden(options.hidden), logits(test.num_classes());
            size_t correct = 0;
            double loss = 0;
            for (size_t row = 0; row < test.n; ++row) {
                const size_t offset = row * test.num_attrs();
                FnnCpu::forward(reference.params_, indices.data() + offset, values.data() + offset,
                                test.num_attrs(), hidden, logits);
                correct += std::max_element(logits.begin(), logits.end()) - logits.begin() == test.y[row];
                loss += FnnCpu::softmax_loss_and_delta(logits, test.y[row]);
            }
            require(curve[epoch - 1].correct == correct, "validation accuracy differs");
            expect_close("validation loss", loss / test.n, curve[epoch - 1].mean_loss);
        }
        std::puts("PASS  Classifier predictions and refit");
    }
};

}  // namespace ml

int main(int argc, char** argv) {
    validation::verbose = argc == 2 && std::string_view(argv[1]) == "--verbose";
    if (argc != 1 && !validation::verbose) {
        std::fprintf(stderr, "usage: %s [--verbose]\n", argv[0]);
        return 2;
    }
    try {
#ifdef FNN_NATIVE_CUDA_TEST
        int devices = 0;
        const cudaError_t status = cudaGetDeviceCount(&devices);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            status == cudaErrorInitializationError || (status == cudaSuccess && devices == 0)) {
            std::puts("Native CUDA check skipped because no usable CUDA device is available");
            return 77;
        }
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        std::printf("Native CUDA parity on %s\n", ml::fnn_gpu_device_name().c_str());
#else
        std::puts("CUDA parity using serial host emulation");
#endif
        if (validation::verbose) std::printf("Floating-point tolerance %.0e absolute + %.0e relative\n",
                    ml::abs_tolerance, ml::rel_tolerance);
        ml::FnnCudaChecks::check_batches();
        ml::FnnCudaChecks::check_classifier();
        std::puts("FNN CUDA parity checks passed");
        // Preserve the result when stdout is captured by a test runner.
        std::fflush(stdout);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FNN CUDA parity failed: %s\n", error.what());
        return 1;
    }
}
