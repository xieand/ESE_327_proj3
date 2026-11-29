#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>

#include "runner.h"
#include "util.h"

int main(int argc, char** argv) {
    try {
        ml::Args args(argc, argv);
        if (args.flag("--help") || argc == 1) {
            std::printf("Usage: %s <table.csv> [options]\n%s", argv[0], ml::run_options_help());
            return argc == 1 ? 2 : 0;
        }

        ml::RunOptions options;
        ml::parse_run_options(args, options);
        if (args.rest().size() != 1) throw std::invalid_argument("expected one typed CSV input path");
        options.input = args.rest().front();

        ml::Timer timer;
        const ml::Dataset data = ml::load_table(options.input);
        ml::RunInfo info;
        info.algorithm = "majority";
        info.read_ms = timer.ms();
        ml::run_evaluation(data, options, info, [] { return std::make_unique<ml::MajorityClassifier>(); });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
