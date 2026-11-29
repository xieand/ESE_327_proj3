#include "fnn.h"
#include "validation_output.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void expect_near(const char* name, double expected, double actual, double tolerance) {
    const double error = std::abs(expected - actual);
    if (validation::verbose) std::printf("  %-24s expected % .9f  actual % .9f  abs error %.3e  tolerance %.1e\n",
                name, expected, actual, error, tolerance);
    if (!(error <= tolerance)) {
        std::fprintf(stderr, "%s expected %.12g, got %.12g (tolerance %.1e)\n", name, expected, actual, tolerance);
        throw std::runtime_error(std::string(name) + " differs from its reference value");
    }
}

}  // namespace

namespace ml {

struct FnnTrainingChecks {
    static void xor_learning(const char* path) {
        const Dataset data = load_table(path);
        const std::array<const char*, 4> expected{"0", "1", "1", "0"};
        require(data.num_rows() == expected.size() && data.num_attrs() == 2 && data.num_classes() == 2,
                "unexpected XOR fixture shape");

        FnnOptions options;
        options.hidden = 8;
        options.learning_rate = 0.1;
        options.batch_size = 4;
        options.epochs = 1;
        options.seed = 327;
        FnnCpu first_epoch(options);
        first_epoch.fit(data);

        options.epochs = 300;
        FnnCpu trained(options);
        trained.fit(data);
        const auto predicted = trained.predict(data);

        if (validation::verbose) {
            std::puts("\nXOR fit on all four truth-table rows");
            std::printf("  hidden %d  learning rate %g  batch size %d  epochs %d  seed %llu\n",
                        options.hidden, options.learning_rate, options.batch_size, options.epochs,
                        static_cast<unsigned long long>(options.seed));
        }
        size_t correct = 0;
        for (size_t row = 0; row < expected.size(); ++row) {
            const auto& actual = data.classes.at(predicted.at(row));
            if (validation::verbose || actual != expected[row]) std::printf("  x=(%.0f, %.0f)  expected class %s  actual class %s\n",
                        data.value(row, 0), data.value(row, 1), expected[row], actual.c_str());
            correct += actual == expected[row];
        }
        if (validation::verbose) {
            std::printf("  correct classifications  expected %zu  actual %zu\n", expected.size(), correct);
            std::printf("  mean cross-entropy        initial %.9f  final-epoch %.9f  expected final-epoch < 0.05\n",
                        first_epoch.stats_.last_epoch_loss, trained.stats_.last_epoch_loss);
        }
        require(correct == expected.size(), "FNN failed to learn the XOR truth table");
        require(trained.stats_.last_epoch_loss < 0.05 && trained.stats_.last_epoch_loss < first_epoch.stats_.last_epoch_loss,
                "XOR loss did not reach the target");
        std::printf("PASS  XOR (%zu/%zu correct, loss %.6f)\n", correct, expected.size(), trained.stats_.last_epoch_loss);
    }

    static void partial_batch() {
        Dataset data;
        data.name = "partial_batch";
        Attribute attribute;
        attribute.name = "constant";
        attribute.numeric = true;
        data.attrs.push_back(attribute);
        data.class_name = "class";
        data.classes = {"0", "1"};
        data.n = 3;
        data.x = {5.0f, 5.0f, 5.0f};
        data.y = {0, 1, 0};

        FnnOptions options;
        options.hidden = 2;
        options.learning_rate = 0.25;
        options.batch_size = 2;
        options.epochs = 1;
        options.seed = 327;
        FnnCpu trained(options);
        trained.fit(data);

        // Seed 327 shuffles row IDs to 2, 1, 0. All standardized inputs are 0.
        // The class-0 and class-1 gradients cancel in the full batch.
        // The remaining class-0 row gives output gradient (-1/2, +1/2).
        if (validation::verbose) {
            std::puts("\nPartial final mini-batch");
            std::printf("  hidden %d  learning rate %g  batch size %d  epochs %d  seed %llu\n",
                        options.hidden, options.learning_rate, options.batch_size, options.epochs,
                        static_cast<unsigned long long>(options.seed));
            std::puts("  Raw inputs (5, 5, 5) standardize to (0, 0, 0).");
            std::puts("  Shuffled labels (0, 1) form the full batch. Its gradients cancel.");
            std::puts("  The remaining class-0 row gives output bias gradient (-0.5, +0.5).");
            std::puts("  Expected bias update is -0.25 times that gradient divided by 1.");
            std::printf("  SGD updates              expected 2  actual %zu\n", trained.stats_.updates);
        }
        require(trained.stats_.updates == 2, "expected one full batch and one final partial batch");
        constexpr double tolerance = 1e-8;
        expect_near("hidden bias[0]", 0.0, trained.params_.hidden_bias.at(0), tolerance);
        expect_near("hidden bias[1]", 0.0, trained.params_.hidden_bias.at(1), tolerance);
        expect_near("output bias[0]", 0.125, trained.params_.output_bias.at(0), tolerance);
        expect_near("output bias[1]", -0.125, trained.params_.output_bias.at(1), tolerance);
        expect_near("mean cross-entropy", std::log(2.0), trained.stats_.last_epoch_loss, tolerance);
        std::printf("PASS  Partial final batch (%zu updates)\n", trained.stats_.updates);
    }
};

}  // namespace ml

void check_fnn_training(const char* xor_csv) {
    ml::FnnTrainingChecks::xor_learning(xor_csv);
    ml::FnnTrainingChecks::partial_batch();
}
