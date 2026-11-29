#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "fnn_gpu.h"
#include "runner.h"

// Run one outer split per invocation. Selection sees only its training rows.
int main(int argc, char** argv) {
    try {
        ml::Args args(argc, argv);
        int folds = 10, test_fold = 0;
        ml::FnnOptions options;
        std::string split_path, history_path;
        args.value("--folds", folds);
        args.value("--test-fold", test_fold);
        args.value("--epochs", options.epochs);
        args.value("--load-folds", split_path);
        args.value("--history", history_path);
        if (args.rest().size() != 1 || split_path.empty() || history_path.empty())
            throw std::invalid_argument("usage: fnn_sweep table.csv --load-folds ids --history epochs.csv "
                                        "[--folds K] [--test-fold F] [--epochs N]");
        if (folds < 2 || test_fold < 0 || test_fold >= folds) throw std::invalid_argument("invalid outer fold");
        ml::validate_fnn_options(options);
        const auto data = ml::load_table(args.rest()[0]);
        const auto ids = ml::read_fold_ids(split_path, data.n, folds);
        ml::Split outer;
        for (size_t i = 0; i < ids.size(); ++i)
            (ids[i] == test_fold ? outer.test : outer.train).push_back(static_cast<uint32_t>(i));
        if (outer.test.empty() || outer.train.empty()) throw std::invalid_argument("empty outer split");
        const auto training = ml::take_rows(data, outer.train);
        const auto inner = ml::holdout_split(ml::stratified_holdout_ids(training.y, training.num_classes(),
                                                                        0.2, options.seed + 1));
        const auto fit = ml::take_rows(training, inner.train);
        const auto valid = ml::take_rows(training, inner.test);
        std::ofstream history(history_path);
        history.exceptions(std::ios::failbit | std::ios::badbit);
        history << "fold,hidden,lr,batch_size,epoch,fit_rows,validation_rows,validation_correct,"
                   "validation_accuracy,validation_loss\n" << std::setprecision(12);
        ml::FnnDeviceMemory memory;
        ml::FnnOptions selected;
        size_t most_correct = 0;
        double lowest_loss = std::numeric_limits<double>::infinity();
        for (int width : {16, 64, 128}) {
            for (double rate : {0.01, 0.05, 0.1}) {
                for (int batch : {32, 128, 512}) {
                    options.hidden = width;
                    options.learning_rate = rate;
                    options.batch_size = batch;
                    ml::FnnGpu model(options, memory);
                    const auto scores = model.fit_with_validation(fit, valid);
                    for (int i = 0; i < options.epochs; ++i) {
                        const auto& s = scores[i];
                        history << test_fold << ',' << width << ',' << rate << ',' << batch << ',' << i + 1
                                << ',' << fit.n << ',' << valid.n << ',' << s.correct << ','
                                << static_cast<double>(s.correct) / valid.n << ',' << s.mean_loss << '\n';
                        if (s.correct > most_correct || (s.correct == most_correct && s.mean_loss < lowest_loss)) {
                            most_correct = s.correct;
                            lowest_loss = s.mean_loss;
                            selected = options;
                            selected.epochs = i + 1;
                        }
                    }
                }
            }
        }
        history.close();
        ml::FnnGpu final_model(selected, memory);
        final_model.fit(training);
        const auto test = ml::take_rows(data, outer.test);
        const auto metrics = ml::compute_metrics(test.y, final_model.predict(test), data.num_classes());
        std::cout << std::setprecision(12) << "{\"fold\":" << test_fold << ",\"hidden\":" << selected.hidden
                  << ",\"lr\":" << selected.learning_rate << ",\"batch_size\":" << selected.batch_size
                  << ",\"epochs\":" << selected.epochs << ",\"validation_accuracy\":"
                  << static_cast<double>(most_correct) / valid.n << ",\"validation_loss\":" << lowest_loss
                  << ",\"test_rows\":" << metrics.n << ",\"test_correct\":" << metrics.correct
                  << ",\"device_name\":\"" << ml::json_escape(ml::fnn_gpu_device_name())
                  << "\",\"confusion\":[";
        for (size_t i = 0; i < metrics.confusion.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << metrics.confusion[i];
        }
        std::cout << "]}" << std::endl;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
