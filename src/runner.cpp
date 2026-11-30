#include "runner.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include "util.h"

namespace ml {

Args::Args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) tokens_.emplace_back(argv[i]);
}

bool Args::flag(const std::string& name) {
    for (size_t i = 0; i < tokens_.size(); ++i) {
        if (tokens_[i] == name) {
            tokens_.erase(tokens_.begin() + i);
            return true;
        }
    }
    return false;
}

bool Args::value(const std::string& name, std::string& out) {
    for (size_t i = 0; i < tokens_.size(); ++i) {
        if (tokens_[i] != name) continue;
        if (i + 1 >= tokens_.size()) throw std::invalid_argument(name + " needs a value");
        out = tokens_[i + 1];
        tokens_.erase(tokens_.begin() + i, tokens_.begin() + i + 2);
        return true;
    }
    return false;
}

namespace {

template <typename T, typename F>
bool parse_number(Args& args, const std::string& name, T& out, F convert) {
    std::string s;
    if (!args.value(name, s)) return false;
    try {
        size_t used = 0;
        out = static_cast<T>(convert(s, &used));
        if (used != s.size()) throw std::invalid_argument(s);
    } catch (const std::logic_error&) {
        throw std::invalid_argument("bad value '" + s + "' for " + name);
    }
    return true;
}

}  // namespace

std::vector<int32_t> read_fold_ids(const std::string& path, size_t rows, int id_count) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open split file: " + path);
    std::vector<int32_t> ids;
    ids.reserve(rows);
    for (std::string line; std::getline(file, line);) {
        if (ids.size() == rows) throw std::runtime_error("too many rows in split file: " + path);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t used = 0;
        int id = -1;
        try {
            id = std::stoi(line, &used);
        } catch (const std::logic_error&) {
            // Report malformed and out-of-range IDs with their line number.
        }
        if (used != line.size() || id < 0 || id >= id_count)
            throw std::runtime_error(path + ":" + std::to_string(ids.size() + 1) + ": invalid fold id");
        ids.push_back(id);
    }
    if (file.bad()) throw std::runtime_error("cannot read split file: " + path);
    if (ids.size() != rows) throw std::runtime_error("split file row count differs from dataset: " + path);
    return ids;
}

namespace {

void write_fold_ids(const std::string& path, const std::vector<int32_t>& ids) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open output file: " + path);
    for (int32_t id : ids) file << id << '\n';
    file.close();
    if (!file) throw std::runtime_error("cannot write split file: " + path);
}

}  // namespace

bool Args::value(const std::string& name, int& out) {
    return parse_number(*this, name, out, [](const std::string& s, size_t* n) { return std::stoi(s, n); });
}
bool Args::value(const std::string& name, uint64_t& out) {
    return parse_number(*this, name, out, [](const std::string& s, size_t* n) { return std::stoull(s, n); });
}
bool Args::value(const std::string& name, double& out) {
    return parse_number(*this, name, out, [](const std::string& s, size_t* n) { return std::stod(s, n); });
}

void parse_run_options(Args& args, RunOptions& opt) {
    args.value("--folds", opt.folds);
    if (args.value("--holdout", opt.holdout) && !(opt.holdout > 0 && opt.holdout < 1))
        throw std::invalid_argument("--holdout must be in (0, 1)");
    if (args.value("--test-fold", opt.test_fold) &&
        (opt.holdout > 0 || opt.test_fold < 0 || opt.test_fold >= opt.folds))
        throw std::invalid_argument("--test-fold must select an existing cross-validation fold");
    if (args.value("--warmup-rows", opt.warmup_rows) && opt.warmup_rows < 1)
        throw std::invalid_argument("--warmup-rows must be positive");
    args.value("--seed", opt.seed);
    args.value("--predictions", opt.predictions);
    args.value("--dump-folds", opt.dump_folds);
    args.value("--load-folds", opt.load_folds);
    opt.json = args.flag("--json");
    opt.quiet = args.flag("--quiet");
    if (opt.folds < 0 || opt.folds == 1) throw std::invalid_argument("--folds must be 0 or at least 2");
}

const char* run_options_help() {
    return "  --folds K            stratified K-fold cross-validation (default 10)\n"
           "                       0 = train and test on the whole table\n"
           "  --holdout F          one stratified split with fraction F as the test set\n"
           "  --test-fold I        evaluate only cross-validation fold I (zero-based)\n"
           "  --warmup-rows N      run an untimed fit and prediction on up to N training rows\n"
           "  --seed S             seed of the split (default 327)\n"
           "  --predictions file   write the predicted label of every tested record\n"
           "  --dump-folds file    write one fold id per record (holdout: 0=train, 1=test)\n"
           "  --load-folds file    reuse saved ids for this table and split mode\n"
           "  --json               print the run report as one JSON line\n"
           "  --quiet              suppress the text report\n";
}

EvalResult run_evaluation(const Dataset& data, const RunOptions& opt, const RunInfo& info,
                          const ClassifierFactory& make) {
    const int n_classes = data.num_classes();
    const bool holdout = opt.holdout > 0;
    const bool resubstitution = !holdout && opt.folds == 0;
    const char* split_name = holdout ? "holdout" : resubstitution ? "resubstitution" : "kfold";
    std::vector<int32_t> fold_of;
    if (!opt.load_folds.empty()) {
        const int id_count = holdout ? 2 : resubstitution ? 1 : opt.folds;
        fold_of = read_fold_ids(opt.load_folds, data.num_rows(), id_count);
    } else if (holdout) {
        fold_of = stratified_holdout_ids(data.y, n_classes, opt.holdout, opt.seed);
    } else if (resubstitution) {
        fold_of.assign(data.num_rows(), 0);
    } else {
        fold_of = stratified_fold_ids(data.y, n_classes, opt.folds, opt.seed);
    }

    std::vector<Split> splits;
    if (holdout) {
        splits.push_back(holdout_split(fold_of));
    } else if (resubstitution) {
        Split s;
        s.train.resize(data.num_rows());
        std::iota(s.train.begin(), s.train.end(), 0u);
        s.test = s.train;
        splits.push_back(std::move(s));
    } else {
        splits = kfold_splits(fold_of, opt.folds);
        if (opt.test_fold >= 0) {
            Split selected = std::move(splits.at(static_cast<size_t>(opt.test_fold)));
            splits.clear();
            splits.push_back(std::move(selected));
        }
    }

    if (opt.warmup_rows > 0) {
        const auto& train = splits.front().train;
        const size_t count = std::min(train.size(), static_cast<size_t>(opt.warmup_rows));
        const auto sample = take_rows(data, std::vector<uint32_t>(train.begin(), train.begin() + count));
        auto warmup = make();
        warmup->fit(sample);
        warmup->predict(sample);
    }

    EvalResult r = evaluate(data, splits, make);

    if (!opt.dump_folds.empty()) write_fold_ids(opt.dump_folds, fold_of);
    if (!opt.predictions.empty()) {
        std::ofstream file(opt.predictions, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open output file: " + opt.predictions);
        for (int32_t p : r.predictions) file << (p < 0 ? "-" : data.classes[p].c_str()) << '\n';
        file.close();
        if (!file) throw std::runtime_error("cannot write predictions: " + opt.predictions);
    }

    const size_t k = r.folds.size();
    const double train_ms = k ? r.train_ms / k : 0, predict_ms = k ? r.predict_ms / k : 0;
    const double mb = 1024.0 * 1024.0;
    const double host_mb = peak_host_memory_bytes() / mb;
    const double device_mb = (info.device.peak_bytes ? *info.device.peak_bytes : 0) / mb;

    if (opt.json) {
        std::printf("{\"algorithm\":\"%s\",\"device\":\"%s\",\"device_name\":\"%s\",\"options\":\"%s\","
                    "\"dataset\":\"%s\",\"records\":%zu,\"attributes\":%d,\"classes\":%d,\"split\":\"%s\","
                    "\"folds\":%zu,\"seed\":%llu,\"split_source\":\"%s\",\"accuracy\":%.6f,\"accuracy_std\":%.6f,"
                    "\"pooled_accuracy\":%.6f,\"macro_f1\":%.6f,"
                    "\"train_ms\":%.3f,\"predict_ms\":%.3f,\"read_ms\":%.3f,\"peak_host_mb\":%.2f,"
                    "\"peak_device_mb\":%.6f",
                    json_escape(info.algorithm).c_str(), json_escape(info.device.id).c_str(),
                    json_escape(info.device.name).c_str(), json_escape(info.options).c_str(),
                    json_escape(data.name).c_str(), data.num_rows(), data.num_attrs(), n_classes, split_name,
                    k, static_cast<unsigned long long>(opt.seed), opt.load_folds.empty() ? "generated" : "file",
                    r.mean_accuracy, r.std_accuracy, r.pooled.accuracy(), r.pooled.macro_f1(), train_ms, predict_ms,
                    info.read_ms, host_mb, device_mb);
        for (const auto& kv : r.info) std::printf(",\"%s\":%.6g", json_escape(kv.first).c_str(), kv.second);
        if (k == 1) std::printf(",\"train_rows\":%zu,\"test_rows\":%zu", r.folds.front().n_train, r.folds.front().n_test);
        if (opt.test_fold >= 0) std::printf(",\"test_fold\":%d", opt.test_fold);
        if (opt.warmup_rows > 0) std::printf(",\"warmup_rows\":%d", opt.warmup_rows);
        std::printf("}\n");
    } else if (!opt.quiet) {
        std::printf("== %s (%s) on %s\n", info.algorithm.c_str(), info.device.id.c_str(), opt.input.c_str());
        if (!info.device.name.empty()) std::printf("device           : %s\n", info.device.name.c_str());
        if (!info.options.empty()) std::printf("options          : %s\n", info.options.c_str());
        std::printf("records          : %zu  (%d numeric + %d categorical attributes, %d classes)\n", data.num_rows(),
                    data.num_numeric(), data.num_categorical(), n_classes);
        if (holdout)
            std::printf("evaluation       : holdout, %.2f%% tested\n", 100.0 * r.pooled.n / data.num_rows());
        else if (resubstitution)
            std::printf("evaluation       : trained and tested on the whole table\n");
        else if (opt.test_fold >= 0)
            std::printf("evaluation       : fold %d of %d (zero-based)\n", opt.test_fold, opt.folds);
        else
            std::printf("evaluation       : %d-fold cross-validation\n", opt.folds);
        if (!opt.load_folds.empty())
            std::printf("split file       : %s\n", opt.load_folds.c_str());
        else if (!resubstitution)
            std::printf("split seed       : %llu\n", static_cast<unsigned long long>(opt.seed));
        std::printf("accuracy         : %.4f", r.mean_accuracy);
        if (k > 1) std::printf("  (+/- %.4f over folds)", r.std_accuracy);
        std::printf("\nmacro-F1         : %.4f\n", r.pooled.macro_f1());
        for (const auto& kv : r.info) std::printf("%-17s: %.6g\n", kv.first.c_str(), kv.second);
        std::printf("time read        : %10.3f ms\n", info.read_ms);
        std::printf("time train       : %10.3f ms  (mean per fold)\n", train_ms);
        std::printf("time predict     : %10.3f ms  (mean per fold)\n", predict_ms);
        std::printf("peak host memory : %10.2f MB\n", host_mb);
        if (info.device.peak_bytes) std::printf("peak device mem  : %10.6f MB\n", device_mb);
    }
    return r;
}

}  // namespace ml
