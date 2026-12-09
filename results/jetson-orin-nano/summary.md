# Benchmark summary

NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super · CPU: aarch64 · GPU: Orin · GNU 13.3.0, CUDA 13.2.86, Release sm_87 · NV Power Mode: 25W 1

## Time per fold (ms): CPU vs GPU, batch 128

One fold (fold 0, or the holdout split), hidden 128, learning rate 0.1, 5 epochs. Median of 3 fresh processes per device; both devices use the same rows, seed, batch order and number of updates. Times include feature encoding and host-device transfers, and exclude reading the CSV.

| dataset | train rows | test rows | CPU train | GPU train | speedup | CPU predict | GPU predict | speedup |
|---|---|---|---|---|---|---|---|---|
| votes | 391 | 44 | 8.48 | 13.3 | 0.64× | 0.08 | 0.18 | 0.45× |
| tictactoe | 862 | 96 | 15.1 | 12.9 | 1.2× | 0.13 | 0.20 | 0.66× |
| splice | 2,871 | 319 | 137 | 40.8 | 3.4× | 1.01 | 0.65 | 1.5× |
| chess | 2,876 | 320 | 66.3 | 33.7 | 2.0× | 0.59 | 0.51 | 1.2× |
| mushroom | 7,311 | 813 | 147 | 88.2 | 1.7× | 1.23 | 1.20 | 1.0× |
| nursery | 11,664 | 1,296 | 185 | 125 | 1.5× | 1.37 | 1.47 | 0.93× |
| letter | 18,000 | 2,000 | 868 | 181 | 4.8× | 3.25 | 2.56 | 1.3× |
| krkopt | 25,250 | 2,806 | 828 | 253 | 3.3× | 3.06 | 3.25 | 0.94× |
| adult | 43,957 | 4,885 | 748 | 443 | 1.7× | 5.94 | 5.77 | 1.0× |
| connect4 | 60,801 | 6,756 | 1,843 | 796 | 2.3× | 16.9 | 11.5 | 1.5× |
| census | 269,356 | 29,929 | 9,756 | 3,990 | 2.4× | 74.8 | 62.4 | 1.2× |
| covertype | 522,911 | 58,101 | 11,486 | 5,662 | 2.0× | 72.6 | 69.9 | 1.0× |
| poker | 973,759 | 51,251 | 22,921 | 10,276 | 2.2× | 59.7 | 60.7 | 0.98× |

## Batch size

Same rows and epochs; a larger batch means fewer, larger updates.

| dataset | batch | updates | CPU train | GPU train | speedup | GPU device MB |
|---|---|---|---|---|---|---|
| letter | 32 | 2,815 | 914 | 622 | 1.5× | 0.08 |
| letter | 128 | 705 | 868 | 181 | 4.8× | 0.20 |
| letter | 512 | 180 | 850 | 68.3 | 12× | 0.68 |
| covertype | 32 | 81,705 | 12,248 | 16,774 | 0.73× | 0.10 |
| covertype | 128 | 20,430 | 11,486 | 5,662 | 2.0× | 0.22 |
| covertype | 512 | 5,110 | 11,472 | 2,108 | 5.4× | 0.71 |

## Peak memory (MB)

Host: peak resident memory of the process (includes the loaded table and, for the GPU program, the CUDA runtime). Device: peak GPU memory allocated by the CUDA program. Board: peak used RAM of the whole board while the process ran.

| dataset | CPU host | GPU host | GPU device | CPU board | GPU board |
|---|---|---|---|---|---|
| votes | 21 | 347 | 0.23 | 5,131 | 5,326 |
| tictactoe | 21 | 352 | 0.18 | 5,158 | 5,334 |
| splice | 21 | 362 | 0.64 | 5,177 | 5,371 |
| chess | 21 | 344 | 0.29 | 5,265 | 5,457 |
| mushroom | 22 | 361 | 0.34 | 5,259 | 5,449 |
| nursery | 23 | 354 | 0.19 | 5,236 | 5,436 |
| letter | 23 | 358 | 0.20 | 5,239 | 5,411 |
| krkopt | 23 | 345 | 0.20 | 5,258 | 5,440 |
| adult | 27 | 354 | 0.30 | 5,256 | 5,455 |
| connect4 | 46 | 414 | 0.38 | 5,266 | 5,493 |
| census | 243 | 556 | 0.93 | 5,487 | 5,538 |
| covertype | 160 | 473 | 0.22 | 5,182 | 5,384 |
| poker | 197 | 537 | 0.19 | 5,444 | 5,549 |

Every row of these tables is in `bench.csv`; the per-repeat timings, the sweep curves and the split hashes are in `raw/`.
