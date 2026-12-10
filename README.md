# Feedforward neural network in C++ and CUDA

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue) ![CUDA](https://img.shields.io/badge/CUDA-13.5-76b900) ![datasets](<https://img.shields.io/badge/UCI%20datasets-13-orange>)

A feedforward neural network (one ReLU hidden layer, softmax output, mini-batch SGD on
cross-entropy) written from scratch in C++17, once as a sequential CPU program and once as a
CUDA program, evaluated against the four classifiers of Project 2 on the same 13 UCI
datasets and the same saved splits. Course project for ESE 327 (Project 3), Stony Brook
University.

| program          | what it does                                                                                                                                        |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fnn_cpu`      | sequential reference: reads the sparse encoded rows directly                                                                                        |
| `fnn_gpu`      | cuBLAS SGEMM for the forward and backward products, CUDA kernels for bias, ReLU, softmax cross-entropy, SGD and prediction; weights stay on the GPU |
| `fnn_sweep`    | trains all 27 hyperparameter settings of the validation sweep on the GPU                                                                            |
| `dataset_info` | loads a table, makes or replays the saved splits                                                                                                    |

**Highlights**

* **The same network on both devices.** CPU and CUDA share initialization, batch order and
  update count; the largest gradient difference on the RTX 3060 Ti is 5.96 × 10⁻⁸ and all 14
  saved-fold prediction checks agree.
* **1.5 to 4.5× faster training on the desktop GPU** on the 11 datasets above 1,000 records at batch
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
* [Linux with CMake](#linux-with-cmake)
* [Linux with the Makefile](#linux-with-the-makefile)
* [Reproducing the benchmarks](#reproducing-the-benchmarks)
* [Report](#report)
* [Repository layout](#repository-layout)

## Results

### Machines

|                                         | Desktop                                                           | Embedded                                           |
| --------------------------------------- | ----------------------------------------------------------------- | -------------------------------------------------- |
| CPU (runs `fnn_cpu`, single-threaded) | Intel Core i5-12400F                                              | Jetson Orin Nano, 6-core Arm Cortex-A78AE          |
| GPU (runs `fnn_gpu`)                  | NVIDIA GeForce RTX 3060 Ti, compute capability 8.6, driver 621.40 | Orin integrated Ampere GPU, compute capability 8.7 |
| Software                                | Windows 11; MSVC 19.44, CUDA 13.5, CMake Release                  | Linux 6.8.12-tegra, GNU 13.3, CUDA 13.2.86, Release, 25 W                               |

### Accuracy

Mean fold accuracy (%) on the same saved splits for every classifier: stratified 10-fold
cross-validation with seed 327, and one stratified holdout split (\*) on the three largest
tables (10% of census and covertype, 5% of poker). The baselines are the Project 2 CPU
programs.

| dataset     |   records |             FNN | decision tree (gain) |    naive Bayes |       kNN (k=5) | logistic regression |
| ----------- | --------: | --------------: | -------------------: | -------------: | --------------: | ------------------: |
| votes       |       435 |            95.4 |                 93.1 |           90.1 |            92.4 |      **96.3** |
| tictactoe   |       958 |            98.1 |                 86.2 |           69.5 |  **98.5** |                98.3 |
| splice      |     3,190 |            94.7 |                 91.2 | **95.4** |            79.8 |                94.6 |
| chess       |     3,196 |            97.2 |       **99.7** |           87.7 |            96.3 |                96.9 |
| mushroom    |     8,124 | **100.0** |      **100.0** |           95.5 | **100.0** |     **100.0** |
| nursery     |    12,960 |  **99.8** |                 98.9 |           90.2 |            98.1 |                92.5 |
| letter      |    20,000 |            93.2 |                 88.2 |           64.2 |  **95.4** |                77.3 |
| krkopt      |    28,056 |            56.9 |       **72.8** |           24.7 |            57.7 |                32.7 |
| adult       |    48,842 |  **85.6** |                 81.7 |           83.2 |            82.8 |                85.2 |
| connect4    |    67,557 |            77.8 |                 75.8 |           72.2 |  **80.9** |                75.7 |
| census\*    |   299,285 |  **95.5** |                 93.5 |           85.5 |            94.4 |                95.2 |
| covertype\* |   581,012 |            83.8 |       **95.2** |           65.8 |            94.0 |                72.5 |
| poker\*     | 1,025,010 |            52.8 |                 51.9 |           50.1 |  **53.5** |                50.1 |

![Accuracy of every classifier on every dataset](results/rtx3060ti/accuracy.png)

### Desktop GPU speedup

Training and prediction time per fold in milliseconds, batch size 128, 128 hidden units,
learning rate 0.1, 5 epochs. One fold per dataset (fold 0, or the holdout split), median
of 3 fresh processes per device. Times include feature encoding and host-device
transfers. Speedup = CPU time / GPU time.

| dataset   | train rows | CPU train | GPU train | **speedup** | CPU predict | GPU predict | **speedup** |
| --------- | ---------: | --------: | --------: | ----------------: | ----------: | ----------: | ----------------: |
| poker     |    973,759 |    12,593 |     5,689 |   **2.2×** |        48.7 |        32.2 |   **1.5×** |
| covertype |    522,911 |     6,890 |     3,059 |   **2.3×** |        58.5 |        34.7 |   **1.7×** |
| census    |    269,356 |     7,450 |     2,304 |   **3.2×** |        65.4 |        33.6 |   **1.9×** |
| connect4  |     60,801 |     1,495 |       485 |   **3.1×** |        15.1 |        6.53 |   **2.3×** |
| adult     |     43,957 |       486 |       267 |   **1.8×** |        4.36 |        2.76 |   **1.6×** |
| krkopt    |     25,250 |       425 |       148 |   **2.9×** |        3.40 |        1.50 |   **2.3×** |
| letter    |     18,000 |       470 |       110 |   **4.3×** |        3.63 |        1.22 |   **3.0×** |
| nursery   |     11,664 |       112 |      73.6 |   **1.5×** |        0.94 |        0.77 |   **1.2×** |
| mushroom  |      7,311 |       112 |      55.0 |   **2.0×** |        1.05 |        0.64 |   **1.7×** |
| chess     |      2,876 |      63.7 |      18.7 |   **3.4×** |        0.65 |        0.25 |   **2.6×** |
| splice    |      2,871 |       106 |      23.4 |   **4.5×** |        1.22 |        0.40 |   **3.1×** |
| tictactoe |        862 |      7.21 |      6.01 |   **1.2×** |        0.07 |        0.09 |            0.78× |
| votes     |        391 |      4.64 |      7.96 |            0.58× |        0.05 |        0.08 |            0.59× |

### Desktop and lab comparison

At batch 128, CUDA trained faster on 12 of the 13 datasets on both machines. Letter
had the largest Jetson training speedup (868 ms on CPU, 181 ms on GPU, or 4.8×).
The desktop GPU finished the same fold in 110 ms despite its smaller 4.3× speedup.
For poker, the Jetson cut training from 22.9 s to 10.3 s, while prediction took
59.7 ms on CPU and 60.7 ms on GPU. The lab run also passed the native CUDA parity checks.

![Training and prediction speedup for the desktop and lab Jetson, relative to each machine's CPU](results/desktop-vs-lab.png)

[Jetson timing and peak memory](results/jetson-orin-nano/summary.md) · [Lab parity log](results/jetson-orin-nano/raw/cuda_parity.txt)

### Desktop batch size

With the rows and epochs fixed, a larger batch means fewer, larger updates. The CPU time
barely moves; the GPU time falls with the number of kernel launches and transfers.

| dataset   | batch | updates | CPU train | GPU train | **speedup** | GPU memory (MB) |
| --------- | ----: | ------: | --------: | --------: | ----------------: | --------------: |
| letter    |    32 |   2,815 |       495 |       431 |   **1.1×** |            0.08 |
| letter    |   128 |     705 |       470 |       110 |   **4.3×** |            0.20 |
| letter    |   512 |     180 |       457 |      32.8 |    **14×** |            0.68 |
| covertype |    32 |  81,705 |     7,200 |    11,309 |            0.64× |            0.10 |
| covertype |   128 |  20,430 |     6,890 |     3,059 |   **2.3×** |            0.22 |
| covertype |   512 |   5,110 |     6,525 |     1,170 |   **5.6×** |            0.71 |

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

| check                    | result                                                                                                                                      | log                                                                          |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| CPU backpropagation      | worked 2 → 2 → 2 example, all 12 gradients against central finite differences (max error 1.957 × 10⁻⁸), XOR, and a partial final batch | [`cpu_checks.txt`](results/validation/cpu_checks.txt)                       |
| CUDA host emulation      | full and partial batches, tied logits and predictions match the CPU                                                                         | [`cuda_emulation.txt`](results/validation/cuda_emulation.txt)               |
| native CUDA, RTX 3060 Ti | max gradient difference 5.96 × 10⁻⁸; Compute Sanitizer reports zero errors and leaks; all 14 saved-fold predictions agree                | [`cuda_native_rtx3060ti.txt`](results/validation/cuda_native_rtx3060ti.txt) |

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

## Linux with CMake

From the repo root, use CMake 3.18+, a C++17 compiler, and the CUDA Toolkit with cuBLAS.
These commands build both classifiers, run the tests, and evaluate the bundled example
on the same three folds. Architecture `86` targets the RTX 3060 Ti. Use `87` for a Jetson
Orin Nano, or set the architecture for your own GPU.

```bash
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DFNN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/cuda --parallel
ctest --test-dir build/cuda --output-on-failure
./build/cuda/fnn_cpu data/examples/buys_computer.csv --folds 3 --json
./build/cuda/fnn_gpu data/examples/buys_computer.csv --folds 3 --json
```

For a CPU-only run, omit both CUDA options from the configure command in a fresh build
directory and run the CPU example. On Windows, the CUDA build uses the x64 Visual Studio
developer prompt with `-G Ninja` and the CUDA runtime DLL directory on `PATH`.

## Linux with the Makefile

From the repo root, use GNU Make and a C++17 compiler for the first two commands.
The last two also require the CUDA Toolkit with cuBLAS and a compatible NVIDIA GPU.

```bash
make all test
./bin/fnn_cpu data/examples/buys_computer.csv --folds 3 --json
make gpu test-gpu CUDA_ARCH=sm_86
./bin/fnn_gpu data/examples/buys_computer.csv --folds 3 --json
```

Set `CUDA_ARCH` for your GPU (`sm_87` on the Orin Nano). Both build methods use seed 327
by default. The JSON output includes accuracy, macro-F1, and training and prediction
times per fold.

## Reproducing the benchmarks

### CMake

To reproduce the desktop timing sweep on all 13 UCI datasets, use the Release build above:

```bash
python3 scripts/fetch_uci.py
python3 scripts/make_splits.py --binary build/cuda/dataset_info
python3 scripts/benchmark.py --build-dir build/cuda --target desktop --out results/desktop
```

Results go to `results/desktop/summary.md` and `bench.csv`, with plots if Matplotlib is
installed. On the Orin Nano, use `--target jetson --out results/jetson-orin-nano`.

Rebuild the comparison plot from the two recorded benchmark tables with Matplotlib:

```bash
python3 scripts/compare_machines.py results/rtx3060ti results/jetson-orin-nano --out results/desktop-vs-lab.png
```

### Makefile

To compare the Makefile binaries on the same saved UCI splits, run:

```bash
python3 scripts/fetch_uci.py votes
python3 scripts/make_splits.py votes
./bin/fnn_cpu data/uci/votes.csv --load-folds data/splits/votes.folds --json
./bin/fnn_gpu data/uci/votes.csv --load-folds data/splits/votes.folds --json
```

Each command reports its own timings. The full timing sweep above requires CMake because
the benchmark driver reads compiler and architecture settings from the CMake build directory.

<details>
<summary>Reproduce the accuracy comparison with Project 2 (either build)</summary>

Fetch all 13 datasets and generate their splits by omitting dataset names from the two
Python preparation commands for your build. Build the four CPU baselines with `make cpu`
in the sibling [Parallel-Decision-Tree checkout](https://github.com/xieand/Parallel-Decision-Tree/tree/ec9348641b7c690061d734dcb8c24f840090de22).
The scripts also recognize the sibling checkout name `ESE_327_proj2`. For another location,
pass `--baseline-dir PATH/TO/bin`. From this repo's root, set `fnn_dir` to your build's executable directory:

```bash
fnn_dir=bin  # use build/cuda for CMake
for dataset in tictactoe letter covertype; do
  python3 scripts/accuracy_sweep.py "$dataset" --fnn-dir "$fnn_dir"
done
python3 scripts/accuracy_compare.py baselines
python3 scripts/accuracy_compare.py finish --fnn-dir "$fnn_dir"
```

The accuracy drivers write their results to `results/rtx3060ti/raw/`.

</details>

## Report

The hardcopy report covers the forward and backward equations, the worked validation
example, the hyperparameter sweep, classifier accuracy, and CPU/CUDA timing and memory.
[Concise Word report](report/ESE327_Project3_Report.docx) · [Detailed PDF](report/ese327-project3.pdf) · [Detailed browser version](report/ese327-project3.html)

Rebuild it with Python 3.10 or newer and Chrome, Chromium, or Edge using
`python report/build_report.py`. The report includes the desktop and Jetson timing tables, peak memory and the cross-machine figure.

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
