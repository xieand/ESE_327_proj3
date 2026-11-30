# Feedforward neural network in C++ and CUDA

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue) ![CUDA](https://img.shields.io/badge/CUDA-13.5-76b900) ![datasets](https://img.shields.io/badge/UCI%20datasets-13-orange)

A feedforward neural network (one ReLU hidden layer, softmax output, mini-batch SGD on
cross-entropy) written from scratch in C++17, once as a sequential CPU program and once as a
CUDA program, evaluated against the four classifiers of Project 2 on the same 13 UCI
datasets and the same saved splits. Course project for ESE 327 (Project 3), Stony Brook
University.

| program | what it does |
|---|---|
| `fnn_cpu` | sequential reference: reads the sparse encoded rows directly |
| `fnn_gpu` | cuBLAS SGEMM for the forward and backward products, CUDA kernels for bias, ReLU, softmax cross-entropy, SGD and prediction; weights stay on the GPU |
| `fnn_sweep` | trains all 27 hyperparameter settings of the validation sweep on the GPU |
| `dataset_info` | loads a table, makes or replays the saved splits |

**Highlights**

* **The same network on both devices.** CPU and CUDA share initialization, batch order and
  update count; the largest gradient difference on the RTX 3060 Ti is 5.96 × 10⁻⁸ and all 14
  saved-fold prediction checks agree.
* **1.5 to 4.5× faster training on the GPU** on the 11 datasets above 1,000 records at batch
  size 128, and up to 14× at batch size 512 (letter: 457 ms to 32.8 ms per fold).
  Only the smallest table, votes, trains slower on the GPU.
* **The most accurate classifier, or tied for it, on 4 of the 13 datasets** (nursery,
  adult, census, mushroom), and the best macro-F1 on 6. It trails the decision tree by
  15.9 points on krkopt and 11.4 points on covertype.
* **13 benchmark datasets** from the UCI Machine Learning Repository, from 435 to
  1,025,010 records.

![GPU speedup overview](results/overview.png)

---

## Contents

* [Results](#results)
* [Correctness](#correctness)
* [How it works](#how-it-works)
* [Building](#building)
* [Usage](#usage)
* [Reproducing the benchmarks](#reproducing-the-benchmarks)
* [Report](#report)
* [Repository layout](#repository-layout)

## Results

### Machines

| | Desktop | Embedded |
|---|---|---|
| CPU (runs `fnn_cpu`, single-threaded) | Intel Core i5-12400F | Jetson Orin Nano, 6-core Arm Cortex-A78AE |
| GPU (runs `fnn_gpu`) | NVIDIA GeForce RTX 3060 Ti, compute capability 8.6, driver 621.40 | Orin integrated Ampere GPU, compute capability 8.7 |
| Software | Windows 11; MSVC 19.44, CUDA 13.5, CMake Release | pending board access |

### Accuracy

Mean fold accuracy (%) on the same saved splits for every classifier: stratified 10-fold
cross-validation with seed 327, and one stratified holdout split (\*) on the three largest
tables (10% of census and covertype, 5% of poker). The baselines are the Project 2 CPU
programs.

| dataset | records | FNN | decision tree (gain) | naive Bayes | kNN (k=5) | logistic regression |
|---|---:|---:|---:|---:|---:|---:|
| votes | 435 | 95.4 | 93.1 | 90.1 | 92.4 | **96.3** |
| tictactoe | 958 | 98.1 | 86.2 | 69.5 | **98.5** | 98.3 |
| splice | 3,190 | 94.7 | 91.2 | **95.4** | 79.8 | 94.6 |
| chess | 3,196 | 97.2 | **99.7** | 87.7 | 96.3 | 96.9 |
| mushroom | 8,124 | **100.0** | **100.0** | 95.5 | **100.0** | **100.0** |
| nursery | 12,960 | **99.8** | 98.9 | 90.2 | 98.1 | 92.5 |
| letter | 20,000 | 93.2 | 88.2 | 64.2 | **95.4** | 77.3 |
| krkopt | 28,056 | 56.9 | **72.8** | 24.7 | 57.7 | 32.7 |
| adult | 48,842 | **85.6** | 81.7 | 83.2 | 82.8 | 85.2 |
| connect4 | 67,557 | 77.8 | 75.8 | 72.2 | **80.9** | 75.7 |
| census\* | 299,285 | **95.5** | 93.5 | 85.5 | 94.4 | 95.2 |
| covertype\* | 581,012 | 83.8 | **95.2** | 65.8 | 94.0 | 72.5 |
| poker\* | 1,025,010 | 52.8 | 51.9 | 50.1 | **53.5** | 50.1 |

![Accuracy of every classifier on every dataset](results/rtx3060ti/accuracy.png)

### GPU speedup

Training and prediction time per fold in milliseconds, batch size 128, 128 hidden units,
learning rate 0.1, 5 epochs. One fold per dataset (fold 0, or the holdout split), median
of 3 fresh processes per device. Times include feature encoding and host-device
transfers. Speedup = CPU time / GPU time.

| dataset | train rows | CPU train | GPU train | **speedup** | CPU predict | GPU predict | **speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| poker | 973,759 | 12,593 | 5,689 | **2.2×** | 48.7 | 32.2 | **1.5×** |
| covertype | 522,911 | 6,890 | 3,059 | **2.3×** | 58.5 | 34.7 | **1.7×** |
| census | 269,356 | 7,450 | 2,304 | **3.2×** | 65.4 | 33.6 | **1.9×** |
| connect4 | 60,801 | 1,495 | 485 | **3.1×** | 15.1 | 6.53 | **2.3×** |
| adult | 43,957 | 486 | 267 | **1.8×** | 4.36 | 2.76 | **1.6×** |
| krkopt | 25,250 | 425 | 148 | **2.9×** | 3.40 | 1.50 | **2.3×** |
| letter | 18,000 | 470 | 110 | **4.3×** | 3.63 | 1.22 | **3.0×** |
| nursery | 11,664 | 112 | 73.6 | **1.5×** | 0.94 | 0.77 | **1.2×** |
| mushroom | 7,311 | 112 | 55.0 | **2.0×** | 1.05 | 0.64 | **1.7×** |
| chess | 2,876 | 63.7 | 18.7 | **3.4×** | 0.65 | 0.25 | **2.6×** |
| splice | 2,871 | 106 | 23.4 | **4.5×** | 1.22 | 0.40 | **3.1×** |
| tictactoe | 862 | 7.21 | 6.01 | **1.2×** | 0.07 | 0.09 | 0.78× |
| votes | 391 | 4.64 | 7.96 | 0.58× | 0.05 | 0.08 | 0.59× |

### Batch size

With the rows and epochs fixed, a larger batch means fewer, larger updates. The CPU time
barely moves; the GPU time falls with the number of kernel launches and transfers.

| dataset | batch | updates | CPU train | GPU train | **speedup** | GPU memory (MB) |
|---|---:|---:|---:|---:|---:|---:|
| letter | 32 | 2,815 | 495 | 431 | **1.1×** | 0.08 |
| letter | 128 | 705 | 470 | 110 | **4.3×** | 0.20 |
| letter | 512 | 180 | 457 | 32.8 | **14×** | 0.68 |
| covertype | 32 | 81,705 | 7,200 | 11,309 | 0.64× | 0.10 |
| covertype | 128 | 20,430 | 6,890 | 3,059 | **2.3×** | 0.22 |
| covertype | 512 | 5,110 | 6,525 | 1,170 | **5.6×** | 0.71 |

![Training time and GPU memory by batch size](results/rtx3060ti/batch_size.png)

### Hyperparameters

On tictactoe, letter and covertype every outer training split holds out a stratified 20%
validation set and tries 27 settings (hidden 16, 64, 128; learning rate 0.01, 0.05, 0.1;
batch 32, 128, 512) for 20 epochs; the best setting and epoch is refit on the whole outer
training split. The other ten datasets use the setting with the best validation accuracy
averaged over the three: **128 hidden units, learning rate 0.1, batch 32, 20 epochs**
(91.51%).

![Validation accuracy and cross-entropy by epoch](results/rtx3060ti/tuning.png)

Every table, including macro-F1, the setting chosen in every outer fold and peak host and
device memory, is in [`results/rtx3060ti/summary.md`](results/rtx3060ti/summary.md). The
data is in the `bench.csv` next to it, one row per dataset, configuration and device.

<details>
<summary><b>Speedup per dataset (RTX 3060 Ti)</b></summary>

![speedup](results/rtx3060ti/speedup.png)

</details>

## Correctness

| check | result | log |
|---|---|---|
| CPU backpropagation | worked 2 → 2 → 2 example, all 12 gradients against central finite differences (max error 1.957 × 10⁻⁸), XOR, and a partial final batch | [`cpu_checks.txt`](results/validation/cpu_checks.txt) |
| CUDA host emulation | full and partial batches, tied logits and predictions match the CPU | [`cuda_emulation.txt`](results/validation/cuda_emulation.txt) |
| native CUDA, RTX 3060 Ti | max gradient difference 5.96 × 10⁻⁸; Compute Sanitizer reports zero errors and leaks; all 14 saved-fold predictions agree | [`cuda_native_rtx3060ti.txt`](results/validation/cuda_native_rtx3060ti.txt) |

Run `make test` (`mingw32-make test` on Windows) for the CPU checks and `make test-gpu-emu`
for the host emulation. With a CUDA build, `ctest --test-dir build/cuda --output-on-failure`
runs everything and `ctest --test-dir build/cuda -V -R fnn_gpu_native` prints the native
log. Append `--verbose` to `bin/test_fnn_cpu data/examples/xor.csv`, `test_fnn_gpu_emu` or
`test_fnn_gpu` for every individual comparison.

## How it works

### Feature encoding

The loader separates `class` labels from `num` and `cat` attributes. `ml::Encoder` is fit
on each training subset, then transforms both the training and test rows.

Numeric features use the training mean and population standard deviation. Missing numeric
values map to zero after mean imputation and standardization. Constant or all-missing
training columns use unit scale. Categorical features use one-hot indicators for
categories seen in training and a reserved indicator per column for unseen values. A
categorical `?` is treated as a category.

The encoder returns one feature index and value per attribute per row. This keeps the
input compact and allows dense inputs to be assembled a batch at a time.

### CPU and GPU

```mermaid
flowchart TD
    batch["Compact encoded mini-batch on the host"]
    batch --> cpu["CPU forward and backward passes<br/>Read active features directly"]
    cpu --> cpu_weights["Update CPU weights"]
    batch --> pack["Expand the batch to a dense matrix"]
    pack -->|Upload inputs and labels| gpu["CUDA forward and backward passes"]
    gpu --> gpu_weights["Update resident GPU weights"]
```

`fnn_gpu` uses cuBLAS SGEMM for the forward and backward matrix products. CUDA kernels
handle biases, ReLU, softmax cross-entropy, SGD, and predictions. The trained parameters
and work buffers stay on the device. The host expands one mini-batch at a time from the
compact encoded rows. `peak_device_mb` counts the backend's explicit device allocations.

### Training

The model defaults to one hidden layer with 64 ReLU units and a softmax output. It
minimizes cross-entropy with mini-batch SGD over 20 epochs using a learning rate of 0.05
and a batch size of 128. Override these with `--hidden`, `--lr`, `--batch-size`, and
`--epochs`. `--seed` (default 327) controls weight initialization, mini-batch shuffling,
and split generation. Each fold fits its encoder and model using only the training rows.

The `last_epoch_loss` field averages training losses measured before each batch update in
the final epoch, weighted by batch size within each fold. With cross-validation, the
runner averages this value across folds.

## Building

On Linux, run `make all test`. On Windows with the MSYS2 C++ toolchain, run
`mingw32-make all test`. The Makefile writes the executables to `bin/` (with `.exe` on
Windows). For a CMake build:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

For the CUDA programs on Windows, use the x64 Visual Studio developer prompt with CMake,
Ninja, and the CUDA Toolkit on `PATH`, and put the toolkit's DLL directory on `PATH` when
running them (for CUDA 13.5, `%CUDA_PATH%\bin\x64`). Replace `86` with the compute
capability of your GPU. [NVIDIA compute capability table](https://developer.nvidia.com/cuda/gpus)

```sh
cmake -S . -B build/cuda -G Ninja -DFNN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda
ctest --test-dir build/cuda --output-on-failure
```

The native CTest check reports a skip when CUDA hardware or its driver is unavailable.
On the Jetson Orin Nano, build with a C++17-capable CUDA Toolkit (`make gpu test-gpu
CUDA_ARCH=sm_87`, or CMake with `-DCMAKE_CUDA_ARCHITECTURES=87`). The original Jetson Nano
on JetPack 4.6 ships CUDA 10.2, whose compiler stops at C++14, so it cannot build this
project. [JetPack 4.6](https://developer.nvidia.com/embedded/jetpack-sdk-46) · [CUDA 10.2 compiler options](https://docs.nvidia.com/cuda/archive/10.2/cuda-compiler-driver-nvcc/index.html#std-cxx03-cxx11-cxx14-std)

## Usage

```sh
python scripts/fetch_uci.py        # data/uci/<dataset>.csv (reuses Project 1 and 2 archives)
python scripts/make_splits.py      # data/splits/<dataset>.folds (--binary for a CMake build)

bin/dataset_info data/examples/buys_computer.csv --folds 3 --json   # small local example
bin/fnn_cpu data/uci/votes.csv --load-folds data/splits/votes.folds --json
build/cuda/fnn_gpu data/uci/votes.csv --load-folds data/splits/votes.folds --json
bin/dataset_info data/uci/poker.csv --holdout 0.05 --load-folds data/splits/poker.folds --json
```

Both scripts accept dataset names to process a subset. Split assignment uses seed 327.
Ten datasets use stratified 10-fold cross-validation; census and covertype hold out 10% and
poker 5%, as in Project 2. A split file stores one integer per record: test fold IDs 0 to
9, or 0 for training and 1 for testing in a holdout. Replay with the same CSV row order
and matching `--folds` or `--holdout`; `--dump-folds` exports the assignments a run used.

The JSON report includes mean fold accuracy, pooled accuracy and macro-F1, loading time,
mean training and prediction times per fold, and peak process memory. `fnn_gpu` accepts
the same options as `fnn_cpu`.

## Reproducing the benchmarks

Build the CUDA targets and the four CPU baselines in the sibling
[Parallel-Decision-Tree checkout](https://github.com/xieand/Parallel-Decision-Tree/tree/ec9348641b7c690061d734dcb8c24f840090de22)
(`make cpu` there), prepare the data and splits as above, then:

```sh
# accuracy: nested sweeps on the three representatives, then the other ten datasets
python scripts/accuracy_sweep.py tictactoe --fnn-dir build/cuda --baseline-dir ../Parallel-Decision-Tree/bin
python scripts/accuracy_sweep.py letter --fnn-dir build/cuda --baseline-dir ../Parallel-Decision-Tree/bin
python scripts/accuracy_sweep.py covertype --fnn-dir build/cuda --baseline-dir ../Parallel-Decision-Tree/bin
python scripts/accuracy_compare.py baselines --baseline-dir ../Parallel-Decision-Tree/bin --jobs 3
python scripts/accuracy_compare.py finish --fnn-dir build/cuda

# timing: CPU vs GPU on one fold of every dataset
python scripts/benchmark.py --build-dir build/cuda --target desktop --out results/rtx3060ti

python scripts/summarize.py results/rtx3060ti                 # redraw bench.csv, summary.md, figures from raw/
python scripts/compare_machines.py results/rtx3060ti results/jetson-orin-nano   # overview figure
```

The accuracy drivers check every baseline's exported split IDs against the saved
assignments, and write the sweep curves, fold selections and confusion matrices to
`results/rtx3060ti/raw/`. The timing driver first runs the native CUDA parity check, then
runs each setting in 3 fresh processes per device, alternating which device goes first.
Each process warms up with an untimed fit and prediction on one batch before the measured
fit. Peak host memory is process RSS (peak working set on Windows). Matplotlib is needed
for the figures.

On the Jetson Orin Nano, use CMake 3.18 or newer and an account that can read the power
mode. The driver checks the board model, native CUDA parity, and the data and splits
against the desktop's `raw/splits.csv`, and records JetPack, L4T, build flags and power
mode. It also samples board-wide RAM (`MemTotal - MemAvailable`) every 20 ms.
[Linux memory counters](https://docs.kernel.org/filesystems/proc.html#meminfo) ·
[NVIDIA power mode query](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)

```sh
cmake -S . -B build/jetson -DFNN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build build/jetson --parallel 2
ctest --test-dir build/jetson --output-on-failure
python3 scripts/fetch_uci.py
python3 scripts/make_splits.py --binary build/jetson/dataset_info
python3 scripts/benchmark.py --build-dir build/jetson --target jetson --out results/jetson-orin-nano
```

## Report

The hardcopy report covers the forward and backward equations, the worked validation
example, the hyperparameter sweep, classifier accuracy, and CPU/CUDA timing and memory.
[Print-ready PDF](report/ese327-project3.pdf) · [Browser version](report/ese327-project3.html)

Rebuild it with Python 3.10 or newer and Chrome, Chromium, or Edge using
`python report/build_report.py`. It adds the Jetson timing pages when
`results/jetson-orin-nano/bench.csv` exists.

## Repository layout

```
include/, src/                 network, encoder, runner, CPU and CUDA backends
tests/                         backpropagation, CUDA parity and data pipeline checks
scripts/                       data download, splits, accuracy and timing drivers, figures
report/                        report builder, template, HTML and PDF
results/overview.png           speedup overview (all machines)
results/<machine>/             bench.csv, summary.md and figures
results/<machine>/raw/         per-repeat timings, sweep curves, split hashes, metadata
results/validation/            correctness logs
```
