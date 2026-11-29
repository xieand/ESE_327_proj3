# ESE 327 Project 3

The C++17 data and evaluation code uses Project 1’s 13 UCI benchmarks in Project 2’s typed CSV format. `dataset_info` runs a majority-class baseline through the shared evaluator.

## Implementation roadmap

1. Reuse Project 2’s data loader and evaluation code. Bring over the typed CSV loader, stratified splits, metrics, and JSON output. Standardize numeric features and impute missing numeric values using training-set statistics. One-hot encode categorical features with a reserved value for unseen categories. Save the split indices so every classifier sees the same records. Project 2 evaluation code (C:/Users/sewxi/OneDrive/Documents/GitHub/ESE_327_proj2/src/eval.cpp)
2. Build the C++ CPU reference. Start with one hidden layer of 64 ReLU units, a softmax output, cross-entropy loss, and mini-batch SGD. Implement the forward pass, backpropagation for weights and biases, and parameter updates explicitly. Expose hidden width, learning rate, batch size, epochs, and seed as command-line options.
3. Validate backpropagation before benchmarking. Follow Project 1’s worked-example approach. Hand-calculate the logits, loss, gradients, and one weight update for a 2 → 2 → 2 network. Check the gradients independently with finite differences, verify that the network learns XOR, and test a partial final batch. Save expected and actual values for the report. Project 1 correctness examples (C:/Users/sewxi/OneDrive/Documents/GitHub/ESE_327_proj1/README.md:217)
4. Implement the native CUDA backend. Use cuBLAS for dense matrix products and CUDA kernels for activations, softmax and loss, and parameter updates. Keep weights and reusable buffers on the device and materialize dense inputs one batch at a time. On the Jetson, compare CPU and CUDA logits, gradients, and one update within floating-point tolerances before running the full suite.
5. Measure accuracy and compare classifiers. Sweep hidden widths of 16, 64, and 128, learning rates of 0.01, 0.05, and 0.1, and batch sizes of 32, 128, and 512 on representative datasets such as tic-tac-toe, letter, and covertype. Track validation accuracy and loss by epoch and select settings within the training data. For the final comparison across all 13 datasets, use Project 2’s stratified 10-fold protocol with seed 327 on the first ten. Apply its kNN holdout fractions to every classifier on the three largest datasets: 10% for census and covertype and 5% for poker. Compare accuracy and macro-F1 against the decision tree, naive Bayes, kNN, and logistic regression on those shared splits. Project 2 benchmark protocol (C:/Users/sewxi/OneDrive/Documents/GitHub/ESE_327_proj2/scripts/benchmark.py:38)
6. Time both implementations on the department’s Jetson. Verify the board model and record JetPack, CUDA, compiler flags, and power mode. Run the Jetson CPU and GPU with the same initialization, batch order, and update count. Report median training and inference times after warm-up, include device transfers in wall-clock timing, and report CSV loading separately. Record peak host memory, peak device allocations, and total board RAM usage. Calculate speedup as Jetson CPU time divided by Jetson GPU time.
7. Prepare the hardcopy report. Include the forward and backward equations, the worked validation example, the hyperparameter results, and the baseline accuracy comparison. Use the measured Jetson results to discuss where CUDA saves time, where overhead dominates, and how batch size affects memory. Retain the raw benchmark CSV and test logs so the printed figures and tables can be reproduced.

## Build and test

On Linux, run `make all test`. On Windows with the MSYS2 C++ toolchain, run `mingw32-make all test`.

For a CMake build, use the generator for your installed C++17 toolchain.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The Makefile writes the executable to `bin/dataset_info` (`bin/dataset_info.exe` on Windows). To try the runner with a small local example, run `bin/dataset_info data/examples/buys_computer.csv --folds 3 --json`.

## Prepare the benchmarks

```sh
python scripts/fetch_uci.py
python scripts/make_splits.py
```

The fetch script reuses cached archives from Projects 1 and 2 when available. Both scripts accept dataset names to process a subset. If you built with CMake, pass `--binary` to `make_splits.py` with the path to the resulting executable.

The outputs are `data/uci/<dataset>.csv` and `data/splits/<dataset>.folds`. These generated files and the raw archive cache are ignored by Git and can be recreated with the commands above.

## Use the saved splits

Split assignment uses seed 327. Ten datasets use stratified 10-fold cross-validation. The three largest use Project 2’s holdout fractions of 10% for census and covertype and 5% for poker.

```sh
bin/dataset_info data/uci/votes.csv --load-folds data/splits/votes.folds --json
bin/dataset_info data/uci/poker.csv --holdout 0.05 --load-folds data/splits/poker.folds --json
```

A split file stores one integer per record. Cross-validation uses test fold IDs from 0 to 9. Holdout files use 0 for training and 1 for testing. Replay with the same CSV row order and matching `--folds` or `--holdout` option. The loaded assignments determine the split. Add `--dump-folds` to export the assignments used by a run.

The JSON report includes mean fold accuracy, pooled accuracy and macro-F1, loading time, mean fit and prediction times per fold, and peak process memory.

## Train the CPU reference

```sh
bin/fnn_cpu data/uci/votes.csv --load-folds data/splits/votes.folds --json
```

The Makefile builds `bin/fnn_cpu` (`bin/fnn_cpu.exe` on Windows). The CPU model defaults to one hidden layer with 64 ReLU units and a softmax output. It minimizes cross-entropy with mini-batch SGD over 20 epochs using a learning rate of 0.05 and a batch size of 128.

Override these settings with `--hidden`, `--lr`, `--batch-size`, and `--epochs`. The `--seed` option defaults to 327 and controls weight initialization, mini-batch shuffling, and split generation. When supplied, `--load-folds` fixes split assignments. Each fold fits its encoder and model using only the training rows.

The `last_epoch_loss` field averages training losses measured before each batch update in the final epoch, weighted by batch size within each fold. With cross-validation, the runner averages this value across folds.

## Validate CPU backpropagation

Run `make test` on Linux or `mingw32-make test` on Windows. In a CMake build, `ctest --test-dir build -C Release -V -R fnn_cpu_validation` prints the detailed checks.

- A fixed 2 → 2 → 2 network compares hand-calculated logits, cross-entropy, gradients, and one SGD update with the CPU model.
- Central finite differences of an independent double-precision forward calculation check every weight and bias gradient.
- The training loop fits all four XOR rows and checks their predicted labels and loss.
- Three rows with a batch size of two check the update count and the exact output biases after the one-row final batch.

The [CPU validation log](results/validation/cpu_checks.txt) records inputs, expected and actual values, and tolerances for the report.

## Build and check the CUDA backend

`fnn_gpu` uses cuBLAS SGEMM for the forward and backward matrix products. CUDA kernels handle biases, ReLU, softmax cross-entropy, SGD, and predictions. The trained parameters and work buffers stay on the device. The host expands one mini-batch at a time from the compact encoded rows. `peak_device_mb` counts the backend's explicit device allocations.

Run the small host-emulation check with `make test-gpu-emu` on Linux or `mingw32-make test-gpu-emu` on Windows. It compares the CUDA batch math and one tiny fit against the CPU reference. CTest registers this check as `fnn_gpu_emulation`.
See the [host parity log](results/validation/cuda_emulation.txt) for the observed values.

On the Jetson Orin Nano used in Projects 1 and 2, build the native classifier and run the same small check with a C++17-capable CUDA Toolkit. [NVIDIA compute capability table](https://developer.nvidia.com/cuda/gpus)

```sh
make gpu test-gpu CUDA_ARCH=sm_87
```

The original Jetson Nano on JetPack 4.6 ships CUDA 10.2, whose compiler options stop at C++14. This project’s CUDA build requires C++17. [JetPack 4.6](https://developer.nvidia.com/embedded/jetpack-sdk-46) · [CUDA 10.2 compiler options](https://docs.nvidia.com/cuda/archive/10.2/cuda-compiler-driver-nvcc/index.html#std-cxx03-cxx11-cxx14-std)

For CMake, enable `FNN_ENABLE_CUDA` and select the compute capability of the hardware. On Windows, configure from the x64 Visual Studio developer prompt with the CUDA Toolkit installed. This example targets Orin's compute capability 8.7.

```sh
cmake -S . -B build/cuda -DFNN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda --config Release
ctest --test-dir build/cuda -C Release --output-on-failure -R fnn_gpu_native
```

`fnn_gpu` accepts the same dataset, split files, and training options as `fnn_cpu`. The native CTest check reports a skip when CUDA hardware or its driver is unavailable.

## Feature encoding

The loader separates `class` labels from `num` and `cat` attributes. Fit `ml::Encoder` on each training subset, then use that instance to transform both the training and test rows.

Numeric features use the training mean and population standard deviation. Missing numeric values map to zero after mean imputation and standardization. Constant or all-missing training columns use unit scale. Categorical features use one-hot indicators for categories seen in training and a reserved indicator per column for unseen values. A categorical `?` is treated as a category.

The encoder returns one feature index and value per attribute per row. This keeps the input compact and allows dense inputs to be assembled a batch at a time.
