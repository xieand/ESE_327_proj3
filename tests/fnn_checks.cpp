#include <cstdio>
#include <exception>

void check_fnn_math();
void check_fnn_training(const char* xor_csv);

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <xor.csv>\n", argv[0]);
        return 2;
    }
    try {
        check_fnn_math();
        check_fnn_training(argv[1]);
        std::puts("\nFNN validation passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FNN validation failed: %s\n", e.what());
        return 1;
    }
}
