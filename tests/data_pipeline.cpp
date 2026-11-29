#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "dataset.h"
#include "encode.h"
#include "eval.h"

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_encoder(const ml::Dataset& data) {
    require(data.num_rows() == 6 && data.num_numeric() == 3 && data.num_categorical() == 1, "typed CSV schema");
    require(data.class_name == "label" && data.num_classes() == 2, "class column kept out of attributes");
    const auto train = ml::take_rows(data, {1, 2, 3, 4});
    const auto test = ml::take_rows(data, {0, 5});
    require(train.attrs[1].num_values() == 5, "subset retains the full category dictionary");

    ml::Encoder encoder;
    encoder.fit(train);
    require(encoder.num_features() == 7, "only observed training categories and an unknown slot");

    std::vector<int32_t> index;
    std::vector<float> value;
    encoder.transform(train, index, value);
    require(index == std::vector<int32_t>({0, 2, 5, 6, 0, 3, 5, 6, 0, 2, 5, 6, 0, 4, 5, 6}),
            "seen categories use their own indicators");
    require(value == std::vector<float>({-1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0}),
            "training statistics, numeric mean imputation, constant and all-missing columns");

    encoder.transform(test, index, value);
    require(index == std::vector<int32_t>({0, 1, 5, 6, 0, 1, 5, 6}), "unseen categories share the reserved slot");
    require(value == std::vector<float>({48, 1, 2, 5, 0, 1, 0, 0}), "test values use training statistics");

    encoder.transform(test, index, value, true);
    require(index == std::vector<int32_t>({0, 0, 1, 1, 5, 5, 6, 6}), "column-major indices");
    require(value == std::vector<float>({48, 0, 1, 1, 2, 0, 5, 0}), "column-major values");
}

void check_evaluation(const ml::Dataset& data) {
    const auto ids = ml::stratified_fold_ids(data.y, data.num_classes(), 3, 327);
    require(ids == ml::stratified_fold_ids(data.y, data.num_classes(), 3, 327), "fold ids are reproducible");
    const auto splits = ml::kfold_splits(ids, 3);
    for (const auto& split : splits) {
        require(split.train.size() == 4 && split.test.size() == 2, "balanced train/test sizes");
        require(data.y[split.test[0]] != data.y[split.test[1]], "each test fold has both classes");
    }
    const auto membership = ml::stratified_holdout_ids(data.y, data.num_classes(), 0.3, 327);
    const auto holdout = ml::holdout_split(membership);
    require(holdout.train.size() == 4 && holdout.test.size() == 2, "stratified holdout size");
    for (const auto row : holdout.test) require(membership[row] == 1, "test membership");
    for (const auto row : holdout.train) require(membership[row] == 0, "train membership");

    const auto metrics = ml::compute_metrics({0, 0, 1, 1, 1}, {0, 1, 1, 1, 0}, 2);
    require(metrics.confusion == std::vector<size_t>({1, 1, 1, 2}), "confusion matrix");
    require(std::abs(metrics.accuracy() - 0.6) < 1e-12, "accuracy");
    require(std::abs(metrics.macro_f1() - 7.0 / 12.0) < 1e-12, "macro-F1");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected the path to encoder.csv");
        const auto data = ml::load_table(argv[1]);
        check_encoder(data);
        check_evaluation(data);
        std::puts("Data pipeline checks passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "check failed: %s\n", e.what());
        return 1;
    }
}
