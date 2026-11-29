#include <cstdio>
#include <exception>
#include <string_view>

#include "validation_output.h"

void check_fnn_math();
void check_fnn_training(const char* xor_csv);

int main(int argc, char** argv) {
    validation::verbose = argc == 3 && std::string_view(argv[2]) == "--verbose";
    if (argc != 2 && !validation::verbose) {
        std::fprintf(stderr, "usage: %s <xor.csv> [--verbose]\n", argv[0]);
        return 2;
    }
    try {
        check_fnn_math();
        check_fnn_training(argv[1]);
        std::puts("FNN validation passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FNN validation failed: %s\n", e.what());
        return 1;
    }
}
