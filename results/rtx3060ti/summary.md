# Benchmark summary

CPU: 12th Gen Intel(R) Core(TM) i5-12400F · GPU: NVIDIA GeForce RTX 3060 Ti (CC 8.6, driver 621.40) · MSVC 19.44.35215.0, CUDA 13.5.37, Release sm_86

## Accuracy (%) and macro-F1, same saved splits for every classifier

Mean fold accuracy and macro-F1 pooled over all test rows. Stratified 10-fold cross-validation with seed 327; *: one stratified holdout split (10% of census and covertype, 5% of poker). Bold marks the best classifier on the dataset.

Accuracy (%):

| dataset | records | FNN | decision tree (gain) | naive Bayes | kNN (k=5) | logistic regression |
|---|---|---|---|---|---|---|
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
| census* | 299,285 | **95.5** | 93.5 | 85.5 | 94.4 | 95.2 |
| covertype* | 581,012 | 83.8 | **95.2** | 65.8 | 94.0 | 72.5 |
| poker* | 1,025,010 | 52.8 | 51.9 | 50.1 | **53.5** | 50.1 |

Macro-F1:

| dataset | records | FNN | decision tree (gain) | naive Bayes | kNN (k=5) | logistic regression |
|---|---|---|---|---|---|---|
| votes | 435 | 0.952 | 0.928 | 0.897 | 0.921 | **0.961** |
| tictactoe | 958 | 0.979 | 0.847 | 0.633 | **0.984** | 0.981 |
| splice | 3,190 | 0.942 | 0.903 | **0.949** | 0.798 | 0.940 |
| chess | 3,196 | 0.972 | **0.997** | 0.877 | 0.963 | 0.969 |
| mushroom | 8,124 | **1.000** | **1.000** | 0.954 | **1.000** | **1.000** |
| nursery | 12,960 | **0.794** | 0.770 | 0.566 | 0.707 | 0.708 |
| letter | 20,000 | 0.932 | 0.881 | 0.637 | **0.954** | 0.771 |
| krkopt | 28,056 | 0.500 | **0.682** | 0.241 | 0.492 | 0.307 |
| adult | 48,842 | **0.793** | 0.744 | 0.744 | 0.749 | 0.782 |
| connect4 | 67,557 | **0.617** | 0.608 | 0.483 | 0.575 | 0.501 |
| census* | 299,285 | **0.762** | 0.711 | 0.666 | 0.695 | 0.740 |
| covertype* | 581,012 | 0.741 | **0.919** | 0.527 | 0.896 | 0.525 |
| poker* | 1,025,010 | **0.277** | 0.230 | 0.074 | 0.241 | 0.074 |

## FNN hyperparameters

Nested sweep on tictactoe, letter, covertype: every outer training split holds out a stratified 20% validation set and tries 27 settings (hidden 16, 64, 128; learning rate 0.01, 0.05, 0.1; batch 32, 128, 512) for 20 epochs. The setting and epoch with the best validation accuracy (then lowest cross-entropy) is refit on the whole outer training split.

The other ten datasets use the setting with the best validation accuracy averaged over the three representatives (each weighted equally): hidden 128, learning rate 0.1, batch 32, 20 epochs, 91.51% validation accuracy.

Setting chosen in each outer fold:

| dataset | outer fold | hidden | lr | batch | epochs | validation % | test % |
|---|---|---|---|---|---|---|---|
| tictactoe | 0 | 16 | 0.1 | 32 | 20 | 98.8 | 96.9 |
| tictactoe | 1 | 128 | 0.1 | 32 | 20 | 98.8 | 99.0 |
| tictactoe | 2 | 128 | 0.1 | 32 | 20 | 99.4 | 96.9 |
| tictactoe | 3 | 128 | 0.1 | 32 | 19 | 99.4 | 100.0 |
| tictactoe | 4 | 16 | 0.1 | 32 | 20 | 98.8 | 96.9 |
| tictactoe | 5 | 128 | 0.1 | 32 | 20 | 98.8 | 99.0 |
| tictactoe | 6 | 64 | 0.1 | 32 | 20 | 97.7 | 97.9 |
| tictactoe | 7 | 128 | 0.1 | 32 | 20 | 98.3 | 99.0 |
| tictactoe | 8 | 128 | 0.1 | 32 | 20 | 97.1 | 98.9 |
| tictactoe | 9 | 128 | 0.1 | 32 | 18 | 97.7 | 96.8 |
| letter | 0 | 128 | 0.1 | 32 | 20 | 92.9 | 92.7 |
| letter | 1 | 128 | 0.1 | 32 | 20 | 92.4 | 93.8 |
| letter | 2 | 128 | 0.1 | 32 | 20 | 92.4 | 92.7 |
| letter | 3 | 128 | 0.1 | 32 | 19 | 92.7 | 91.8 |
| letter | 4 | 128 | 0.1 | 32 | 20 | 92.2 | 93.8 |
| letter | 5 | 128 | 0.1 | 32 | 18 | 92.9 | 92.4 |
| letter | 6 | 128 | 0.1 | 32 | 20 | 92.1 | 95.3 |
| letter | 7 | 128 | 0.1 | 32 | 20 | 92.2 | 93.2 |
| letter | 8 | 128 | 0.1 | 32 | 20 | 93.4 | 94.0 |
| letter | 9 | 128 | 0.1 | 32 | 19 | 93.2 | 92.5 |
| covertype | 1 | 128 | 0.05 | 32 | 19 | 84.5 | 83.8 |

## Time per fold (ms): CPU vs GPU, batch 128

One fold (fold 0, or the holdout split), hidden 128, learning rate 0.1, 5 epochs. Median of 3 fresh processes per device; both devices use the same rows, seed, batch order and number of updates. Times include feature encoding and host-device transfers, and exclude reading the CSV.

| dataset | train rows | test rows | CPU train | GPU train | speedup | CPU predict | GPU predict | speedup |
|---|---|---|---|---|---|---|---|---|
| votes | 391 | 44 | 4.64 | 7.96 | 0.58× | 0.05 | 0.08 | 0.59× |
| tictactoe | 862 | 96 | 7.21 | 6.01 | 1.2× | 0.07 | 0.09 | 0.78× |
| splice | 2,871 | 319 | 106 | 23.4 | 4.5× | 1.22 | 0.40 | 3.1× |
| chess | 2,876 | 320 | 63.7 | 18.7 | 3.4× | 0.65 | 0.25 | 2.6× |
| mushroom | 7,311 | 813 | 112 | 55.0 | 2.0× | 1.05 | 0.64 | 1.7× |
| nursery | 11,664 | 1,296 | 112 | 73.6 | 1.5× | 0.94 | 0.77 | 1.2× |
| letter | 18,000 | 2,000 | 470 | 110 | 4.3× | 3.63 | 1.22 | 3.0× |
| krkopt | 25,250 | 2,806 | 425 | 148 | 2.9× | 3.40 | 1.50 | 2.3× |
| adult | 43,957 | 4,885 | 486 | 267 | 1.8× | 4.36 | 2.76 | 1.6× |
| connect4 | 60,801 | 6,756 | 1,495 | 485 | 3.1× | 15.1 | 6.53 | 2.3× |
| census | 269,356 | 29,929 | 7,450 | 2,304 | 3.2× | 65.4 | 33.6 | 1.9× |
| covertype | 522,911 | 58,101 | 6,890 | 3,059 | 2.3× | 58.5 | 34.7 | 1.7× |
| poker | 973,759 | 51,251 | 12,593 | 5,689 | 2.2× | 48.7 | 32.2 | 1.5× |

## Batch size

Same rows and epochs; a larger batch means fewer, larger updates.

| dataset | batch | updates | CPU train | GPU train | speedup | GPU device MB |
|---|---|---|---|---|---|---|
| letter | 32 | 2,815 | 495 | 431 | 1.1× | 0.08 |
| letter | 128 | 705 | 470 | 110 | 4.3× | 0.20 |
| letter | 512 | 180 | 457 | 32.8 | 14× | 0.68 |
| covertype | 32 | 81,705 | 7,200 | 11,309 | 0.64× | 0.10 |
| covertype | 128 | 20,430 | 6,890 | 3,059 | 2.3× | 0.22 |
| covertype | 512 | 5,110 | 6,525 | 1,170 | 5.6× | 0.71 |

## Peak memory (MB)

Host: peak resident memory of the process (includes the loaded table and, for the GPU program, the CUDA runtime). Device: peak GPU memory allocated by the CUDA program.

| dataset | CPU host | GPU host | GPU device |
|---|---|---|---|
| votes | 5 | 394 | 0.23 |
| tictactoe | 5 | 389 | 0.18 |
| splice | 9 | 408 | 0.64 |
| chess | 7 | 391 | 0.29 |
| mushroom | 8 | 397 | 0.34 |
| nursery | 8 | 396 | 0.19 |
| letter | 10 | 394 | 0.20 |
| krkopt | 8 | 392 | 0.20 |
| adult | 16 | 400 | 0.30 |
| connect4 | 48 | 463 | 0.38 |
| census | 233 | 586 | 0.93 |
| covertype | 121 | 505 | 0.22 |
| poker | 185 | 568 | 0.19 |

Every row of these tables is in `bench.csv`; the per-repeat timings, the sweep curves and the split hashes are in `raw/`.
