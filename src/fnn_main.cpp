#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "fnn.h"
#include "runner.h"
#include "util.h"

#ifdef FNN_USE_CUDA
#include "fnn_gpu.h"
#endif

int main(int argc, char** argv) {
    try {
        ml::Args args(argc, argv);
        ml::FnnOptions model;
        if (args.flag("--help") || argc == 1) {
            std::printf("Usage: %s <table.csv> [options]\n%s"
                        "  --hidden N           ReLU units in the hidden layer (default %d)\n"
                        "  --lr R               SGD learning rate (default %g)\n"
                        "  --batch-size N       mini-batch size (default %d)\n"
                        "  --epochs N           number of training epochs (default %d)\n"
                        "\nThe seed also controls weight initialization and mini-batch shuffling.\n",
                        argv[0], ml::run_options_help(),
                        model.hidden, model.learning_rate, model.batch_size, model.epochs);
            return argc == 1 ? 2 : 0;
        }

        ml::RunOptions run;
        ml::parse_run_options(args, run);
        args.value("--hidden", model.hidden);
        args.value("--lr", model.learning_rate);
        args.value("--batch-size", model.batch_size);
        args.value("--epochs", model.epochs);
        model.seed = run.seed;
        if (args.rest().size() != 1) throw std::invalid_argument("expected one typed CSV input path");
        run.input = args.rest().front();

        ml::Timer timer;
        const ml::Dataset data = ml::load_table(run.input);
        ml::RunInfo info;
        info.algorithm = "fnn";
        info.read_ms = timer.ms();
        std::ostringstream description;
        description.precision(std::numeric_limits<double>::digits10);
        description << "hidden=" << model.hidden << " lr=" << model.learning_rate
                    << " batch_size=" << model.batch_size << " epochs=" << model.epochs;
        info.options = description.str();
#ifdef FNN_USE_CUDA
        ml::FnnDeviceMemory memory;
        info.device = {"gpu", ml::fnn_gpu_device_name(), &memory.peak_bytes};
        ml::run_evaluation(data, run, info, [&] { return std::make_unique<ml::FnnGpu>(model, memory); });
#else
        ml::run_evaluation(data, run, info, [model] { return std::make_unique<ml::FnnCpu>(model); });
#endif
        // Flush the report before runtime shutdown so redirected CUDA output reaches the caller.
        std::fflush(stdout);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
