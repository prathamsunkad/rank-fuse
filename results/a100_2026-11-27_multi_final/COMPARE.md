# Final-kernel comparison tables (built by compare.py)

v1 raw: `/home/hice1/psunkad3/scratch/rankfuse/rank-fuse/results/a100_2026-11-23_multi_v1/raw` (found)

### C1. Speedup vs baselines: final rf1_ma, final rf2_ma_splitk, v1 rf1_ma (old Stage 2)

time(baseline) / time(impl) on the same batch; geometric mean (min-max) over shapes x adapters x popularity x rank mix x tokens x 3 seeds. slower = batches where impl is > 5% slower than the baseline.

| r_max | phase | baseline | final rf1_ma | slower | final rf2_ma_splitk | slower | v1 rf1_ma | slower |
|---|---|---|---|---|---|---|---|---|
| 64 | decode | b3_multi | 2.33x (0.88-15.68) | 8/4050 | 2.30x (0.87-18.46) | 12/4050 | 2.52x (0.91-15.89) | 6/4050 |
| 64 | decode | b4_multi_copies | 1.69x (0.78-11.66) | 399/4050 | 1.67x (0.75-11.66) | 543/4050 | 1.83x (0.89-12.36) | 40/4050 |
| 64 | decode | b4_multi_shared | 1.73x (0.77-11.74) | 359/4050 | 1.71x (0.77-11.72) | 487/4050 | 1.87x (0.90-12.47) | 40/4050 |
| 64 | decode | b1_multi | 8.46x (1.56-247.16) | 0/4050 | 8.35x (1.54-259.90) | 0/4050 | 9.14x (1.68-271.79) | 0/4050 |
| 64 | prefill | b3_multi | 2.20x (1.20-7.94) | 0/1620 | 2.27x (1.21-8.53) | 0/1620 | 2.29x (1.23-8.30) | 0/1620 |
| 64 | prefill | b4_multi_copies | 16.92x (7.36-31.75) | 0/1620 | 17.44x (7.57-31.36) | 0/1620 | 17.61x (7.87-31.78) | 0/1620 |
| 64 | prefill | b4_multi_shared | 17.09x (7.39-31.73) | 0/1620 | 17.62x (7.68-31.32) | 0/1620 | 17.79x (7.96-31.90) | 0/1620 |
| 64 | prefill | b1_multi | 6.79x (2.14-25.41) | 0/1620 | 7.00x (2.13-27.31) | 0/1620 | 7.07x (2.30-27.51) | 0/1620 |
| 128 | decode | b3_multi | 2.63x (0.54-15.45) | 41/4050 | 2.66x (0.49-16.81) | 42/4050 | 2.78x (0.49-16.79) | 44/4050 |
| 128 | decode | b4_multi_copies | 1.94x (0.64-14.27) | 488/3600 | 1.96x (0.62-16.93) | 525/3600 | 2.05x (0.69-13.96) | 356/3600 |
| 128 | decode | b4_multi_shared | 2.05x (0.64-14.11) | 424/3600 | 2.08x (0.62-16.89) | 471/3600 | 2.16x (0.70-14.03) | 332/3600 |
| 128 | decode | b1_multi | 6.69x (1.31-173.98) | 0/4050 | 6.76x (1.28-204.50) | 0/4050 | 7.07x (1.30-183.18) | 0/4050 |
| 128 | prefill | b3_multi | 2.47x (0.77-13.30) | 27/1620 | 2.76x (0.72-15.81) | 41/1620 | 2.36x (0.72-14.72) | 59/1620 |
| 128 | prefill | b4_multi_copies | 22.73x (10.25-48.30) | 0/1440 | 25.52x (12.25-50.24) | 0/1440 | 21.66x (8.70-49.48) | 0/1440 |
| 128 | prefill | b4_multi_shared | 23.18x (10.31-49.50) | 0/1440 | 26.02x (12.67-52.11) | 0/1440 | 22.08x (8.78-51.22) | 0/1440 |
| 128 | prefill | b1_multi | 4.79x (1.64-21.89) | 0/1620 | 5.35x (1.63-25.61) | 0/1620 | 4.59x (1.64-24.28) | 0/1620 |
| 256 | decode | b3_multi | 2.78x (0.27-19.96) | 193/4050 | 2.92x (0.27-20.67) | 189/4050 | 2.95x (0.28-21.09) | 189/4050 |
| 256 | decode | b4_multi_copies | 2.00x (0.49-14.22) | 519/3600 | 2.12x (0.47-20.27) | 512/3600 | 2.12x (0.49-14.93) | 446/3600 |
| 256 | decode | b4_multi_shared | 2.22x (0.48-14.99) | 449/3600 | 2.34x (0.47-22.11) | 453/3600 | 2.34x (0.50-15.50) | 389/3600 |
| 256 | decode | b1_multi | 4.54x (0.66-144.09) | 189/4050 | 4.76x (0.66-166.41) | 109/4050 | 4.81x (0.67-146.66) | 128/4050 |
| 256 | prefill | b3_multi | 1.87x (0.39-26.12) | 307/1620 | 2.42x (0.38-32.03) | 200/1620 | 1.85x (0.40-26.21) | 307/1620 |
| 256 | prefill | b4_multi_copies | 18.47x (8.25-91.83) | 0/1440 | 24.20x (10.40-94.26) | 0/1440 | 18.41x (6.30-93.39) | 0/1440 |
| 256 | prefill | b4_multi_shared | 19.05x (8.74-94.09) | 0/1440 | 24.96x (10.93-96.58) | 0/1440 | 18.99x (6.72-96.29) | 0/1440 |
| 256 | prefill | b1_multi | 2.08x (0.71-21.77) | 63/1620 | 2.69x (0.71-23.98) | 47/1620 | 2.07x (0.73-24.05) | 96/1620 |

### C2. Speedup by adapter count (final kernels)

gmean speedup [batches > 5% slower / batches] for rf1_ma and rf2_ma_splitk vs each baseline.

| r_max | phase | adapters | rf1_ma vs b3_multi | rf2_ma_splitk vs b3_multi | rf1_ma vs b4_multi_copies | rf2_ma_splitk vs b4_multi_copies | rf1_ma vs b4_multi_shared | rf2_ma_splitk vs b4_multi_shared | rf1_ma vs b1_multi | rf2_ma_splitk vs b1_multi |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | decode | 1 | 1.67x [6/810] | 1.62x [8/810] | 2.00x [78/810] | 1.95x [125/810] | 1.99x [89/810] | 1.94x [125/810] | 2.41x [0/810] | 2.34x [0/810] |
| 64 | decode | 4 | 2.07x [2/810] | 2.04x [4/810] | 1.89x [99/810] | 1.87x [128/810] | 1.89x [89/810] | 1.87x [121/810] | 5.54x [0/810] | 5.48x [0/810] |
| 64 | decode | 16 | 2.57x [0/810] | 2.54x [0/810] | 1.76x [74/810] | 1.74x [92/810] | 1.79x [60/810] | 1.77x [79/810] | 11.80x [0/810] | 11.64x [0/810] |
| 64 | decode | 64 | 2.76x [0/810] | 2.74x [0/810] | 1.51x [72/810] | 1.50x [95/810] | 1.58x [55/810] | 1.56x [81/810] | 15.66x [0/810] | 15.52x [0/810] |
| 64 | decode | 256 | 2.79x [0/810] | 2.79x [0/810] | 1.37x [76/810] | 1.37x [103/810] | 1.46x [66/810] | 1.46x [81/810] | 17.55x [0/810] | 17.54x [0/810] |
| 64 | prefill | 1 | 1.77x [0/324] | 1.82x [0/324] | 17.35x [0/324] | 17.81x [0/324] | 17.36x [0/324] | 17.82x [0/324] | 4.01x [0/324] | 4.12x [0/324] |
| 64 | prefill | 4 | 2.07x [0/324] | 2.14x [0/324] | 17.19x [0/324] | 17.71x [0/324] | 17.33x [0/324] | 17.85x [0/324] | 5.23x [0/324] | 5.39x [0/324] |
| 64 | prefill | 16 | 2.30x [0/324] | 2.38x [0/324] | 16.89x [0/324] | 17.43x [0/324] | 17.10x [0/324] | 17.65x [0/324] | 7.36x [0/324] | 7.60x [0/324] |
| 64 | prefill | 64 | 2.44x [0/324] | 2.53x [0/324] | 16.63x [0/324] | 17.18x [0/324] | 16.88x [0/324] | 17.43x [0/324] | 9.25x [0/324] | 9.55x [0/324] |
| 64 | prefill | 256 | 2.51x [0/324] | 2.59x [0/324] | 16.54x [0/324] | 17.07x [0/324] | 16.80x [0/324] | 17.34x [0/324] | 10.08x [0/324] | 10.41x [0/324] |
| 128 | decode | 1 | 1.81x [29/810] | 1.79x [27/810] | 2.48x [87/720] | 2.48x [108/720] | 2.50x [79/720] | 2.49x [101/720] | 2.05x [0/810] | 2.03x [0/810] |
| 128 | decode | 4 | 2.37x [12/810] | 2.37x [15/810] | 2.27x [109/720] | 2.28x [117/720] | 2.31x [100/720] | 2.31x [111/720] | 4.55x [0/810] | 4.55x [0/810] |
| 128 | decode | 16 | 2.95x [0/810] | 2.98x [0/810] | 2.01x [92/720] | 2.04x [95/720] | 2.10x [83/720] | 2.13x [86/720] | 9.21x [0/810] | 9.31x [0/810] |
| 128 | decode | 64 | 3.16x [0/810] | 3.22x [0/810] | 1.66x [98/720] | 1.69x [100/720] | 1.81x [81/720] | 1.85x [88/720] | 11.94x [0/810] | 12.13x [0/810] |
| 128 | decode | 256 | 3.15x [0/810] | 3.25x [0/810] | 1.46x [102/720] | 1.51x [105/720] | 1.64x [81/720] | 1.70x [85/720] | 13.08x [0/810] | 13.48x [0/810] |
| 128 | prefill | 1 | 1.93x [12/324] | 2.16x [19/324] | 23.08x [0/288] | 25.95x [0/288] | 23.40x [0/288] | 26.30x [0/288] | 2.87x [0/324] | 3.21x [0/324] |
| 128 | prefill | 4 | 2.32x [12/324] | 2.60x [12/324] | 22.90x [0/288] | 25.82x [0/288] | 23.33x [0/288] | 26.31x [0/288] | 3.67x [0/324] | 4.11x [0/324] |
| 128 | prefill | 16 | 2.59x [3/324] | 2.90x [6/324] | 22.70x [0/288] | 25.56x [0/288] | 23.17x [0/288] | 26.09x [0/288] | 5.17x [0/324] | 5.79x [0/324] |
| 128 | prefill | 64 | 2.77x [0/324] | 3.08x [2/324] | 22.56x [0/288] | 25.19x [0/288] | 23.05x [0/288] | 25.74x [0/288] | 6.53x [0/324] | 7.26x [0/324] |
| 128 | prefill | 256 | 2.84x [0/324] | 3.16x [2/324] | 22.43x [0/288] | 25.12x [0/288] | 22.93x [0/288] | 25.68x [0/288] | 7.12x [0/324] | 7.93x [0/324] |
| 256 | decode | 1 | 1.72x [98/810] | 1.81x [86/810] | 2.49x [101/720] | 2.65x [111/720] | 2.56x [94/720] | 2.72x [100/720] | 1.38x [165/810] | 1.45x [85/810] |
| 256 | decode | 4 | 2.48x [60/810] | 2.62x [63/810] | 2.40x [111/720] | 2.55x [113/720] | 2.54x [101/720] | 2.70x [103/720] | 3.14x [6/810] | 3.32x [6/810] |
| 256 | decode | 16 | 3.33x [23/810] | 3.43x [28/810] | 2.17x [90/720] | 2.25x [89/720] | 2.40x [81/720] | 2.49x [79/720] | 6.45x [6/810] | 6.64x [6/810] |
| 256 | decode | 64 | 3.49x [6/810] | 3.64x [6/810] | 1.72x [100/720] | 1.80x [96/720] | 1.99x [87/720] | 2.08x [86/720] | 8.08x [6/810] | 8.42x [6/810] |
| 256 | decode | 256 | 3.37x [6/810] | 3.60x [6/810] | 1.45x [117/720] | 1.56x [103/720] | 1.72x [86/720] | 1.85x [85/720] | 8.56x [6/810] | 9.13x [6/810] |
| 256 | prefill | 1 | 1.43x [90/324] | 1.85x [62/324] | 18.58x [0/288] | 24.37x [0/288] | 19.09x [0/288] | 25.03x [0/288] | 1.25x [41/324] | 1.62x [28/324] |
| 256 | prefill | 4 | 1.74x [74/324] | 2.27x [51/324] | 18.57x [0/288] | 24.44x [0/288] | 19.15x [0/288] | 25.20x [0/288] | 1.60x [18/324] | 2.08x [14/324] |
| 256 | prefill | 16 | 1.97x [59/324] | 2.55x [39/324] | 18.48x [0/288] | 24.22x [0/288] | 19.08x [0/288] | 25.01x [0/288] | 2.24x [3/324] | 2.90x [4/324] |
| 256 | prefill | 64 | 2.12x [44/324] | 2.74x [26/324] | 18.40x [0/288] | 24.04x [0/288] | 19.00x [0/288] | 24.83x [0/288] | 2.82x [1/324] | 3.64x [1/324] |
| 256 | prefill | 256 | 2.18x [40/324] | 2.81x [22/324] | 18.34x [0/288] | 23.91x [0/288] | 18.95x [0/288] | 24.71x [0/288] | 3.08x [0/324] | 3.97x [0/324] |

### C3. time(rf2_ma_splitk) / time(rf1_ma), per batch (final kernels)

> 1: rf2_ma_splitk slower. Counts: batches where splitk is > 5% / > 10% slower, and > 5% faster.

| r_max | phase | batches | p5 | p50 | p95 | max | splitk >5% slower | >10% slower | splitk >5% faster |
|---|---|---|---|---|---|---|---|---|---|
| 64 | decode | 4050 | 0.941 | 1.012 | 1.087 | 1.824 | 721 | 119 | 326 |
| 64 | prefill | 1620 | 0.904 | 0.977 | 1.013 | 1.044 | 0 | 0 | 464 |
| 64 | all | 5670 | 0.926 | 1.003 | 1.077 | 1.824 | 721 | 119 | 790 |
| 128 | decode | 4050 | 0.877 | 1.000 | 1.098 | 1.634 | 552 | 192 | 806 |
| 128 | prefill | 1620 | 0.719 | 0.894 | 1.073 | 1.104 | 258 | 1 | 978 |
| 128 | all | 5670 | 0.767 | 0.994 | 1.084 | 1.634 | 810 | 193 | 1784 |
| 256 | decode | 4050 | 0.727 | 1.001 | 1.055 | 1.761 | 254 | 46 | 1205 |
| 256 | prefill | 1620 | 0.532 | 0.761 | 1.016 | 1.043 | 0 | 0 | 1009 |
| 256 | all | 5670 | 0.582 | 0.993 | 1.048 | 1.761 | 254 | 46 | 2214 |
| all | all | 17010 | 0.697 | 0.998 | 1.073 | 1.824 | 1785 | 358 | 4788 |

### C3b. time(rf2_ma_splitk) / time(rf1_ma) by r_max x rank mix x tokens

gmean, p95, max and count > 1.05 of the per-batch ratio.

| r_max | rank mix | tokens | batches | gmean | p95 | max | >5% slower |
|---|---|---|---|---|---|---|---|
| 64 | all_max | decode-1 | 270 | 1.049 | 1.114 | 1.156 | 129 |
| 64 | all_max | decode-128 | 270 | 1.018 | 1.065 | 1.102 | 29 |
| 64 | all_max | decode-256 | 270 | 1.006 | 1.032 | 1.067 | 4 |
| 64 | all_max | decode-32 | 270 | 1.023 | 1.068 | 1.105 | 38 |
| 64 | all_max | decode-8 | 270 | 1.037 | 1.091 | 1.120 | 83 |
| 64 | all_max | prefill-2048 | 270 | 1.004 | 1.023 | 1.044 | 0 |
| 64 | all_max | prefill-8192 | 270 | 1.005 | 1.014 | 1.025 | 0 |
| 64 | skew_low | decode-1 | 270 | 1.008 | 1.083 | 1.116 | 51 |
| 64 | skew_low | decode-128 | 270 | 0.991 | 1.073 | 1.121 | 28 |
| 64 | skew_low | decode-256 | 270 | 0.952 | 1.024 | 1.110 | 3 |
| 64 | skew_low | decode-32 | 270 | 1.017 | 1.096 | 1.180 | 54 |
| 64 | skew_low | decode-8 | 270 | 1.020 | 1.094 | 1.149 | 65 |
| 64 | skew_low | prefill-2048 | 270 | 0.971 | 1.002 | 1.028 | 0 |
| 64 | skew_low | prefill-8192 | 270 | 0.940 | 0.994 | 1.002 | 0 |
| 64 | uniform | decode-1 | 270 | 1.035 | 1.148 | 1.824 | 76 |
| 64 | uniform | decode-128 | 270 | 0.998 | 1.062 | 1.174 | 24 |
| 64 | uniform | decode-256 | 270 | 0.979 | 1.032 | 1.062 | 4 |
| 64 | uniform | decode-32 | 270 | 1.020 | 1.082 | 1.134 | 52 |
| 64 | uniform | decode-8 | 270 | 1.034 | 1.115 | 1.239 | 81 |
| 64 | uniform | prefill-2048 | 270 | 0.971 | 1.002 | 1.023 | 0 |
| 64 | uniform | prefill-8192 | 270 | 0.933 | 0.970 | 0.989 | 0 |
| 128 | all_max | decode-1 | 270 | 1.023 | 1.075 | 1.150 | 49 |
| 128 | all_max | decode-128 | 270 | 1.005 | 1.032 | 1.075 | 6 |
| 128 | all_max | decode-256 | 270 | 1.045 | 1.168 | 1.208 | 93 |
| 128 | all_max | decode-32 | 270 | 1.008 | 1.047 | 1.082 | 11 |
| 128 | all_max | decode-8 | 270 | 1.017 | 1.056 | 1.095 | 22 |
| 128 | all_max | prefill-2048 | 270 | 1.040 | 1.079 | 1.083 | 108 |
| 128 | all_max | prefill-8192 | 270 | 1.050 | 1.090 | 1.104 | 150 |
| 128 | skew_low | decode-1 | 270 | 1.006 | 1.080 | 1.184 | 40 |
| 128 | skew_low | decode-128 | 270 | 0.935 | 1.022 | 1.106 | 6 |
| 128 | skew_low | decode-256 | 270 | 0.901 | 1.146 | 1.298 | 45 |
| 128 | skew_low | decode-32 | 270 | 0.980 | 1.074 | 1.157 | 31 |
| 128 | skew_low | decode-8 | 270 | 1.025 | 1.101 | 1.128 | 75 |
| 128 | skew_low | prefill-2048 | 270 | 0.865 | 0.987 | 1.019 | 0 |
| 128 | skew_low | prefill-8192 | 270 | 0.806 | 0.947 | 0.973 | 0 |
| 128 | uniform | decode-1 | 270 | 1.024 | 1.107 | 1.634 | 60 |
| 128 | uniform | decode-128 | 270 | 0.953 | 1.004 | 1.055 | 2 |
| 128 | uniform | decode-256 | 270 | 0.953 | 1.146 | 1.226 | 48 |
| 128 | uniform | decode-32 | 270 | 0.976 | 1.033 | 1.095 | 5 |
| 128 | uniform | decode-8 | 270 | 1.018 | 1.089 | 1.129 | 59 |
| 128 | uniform | prefill-2048 | 270 | 0.843 | 0.959 | 1.043 | 0 |
| 128 | uniform | prefill-8192 | 270 | 0.804 | 0.889 | 0.918 | 0 |
| 256 | all_max | decode-1 | 270 | 1.029 | 1.059 | 1.094 | 35 |
| 256 | all_max | decode-128 | 270 | 1.011 | 1.034 | 1.062 | 4 |
| 256 | all_max | decode-256 | 270 | 1.014 | 1.037 | 1.078 | 5 |
| 256 | all_max | decode-32 | 270 | 1.014 | 1.041 | 1.087 | 7 |
| 256 | all_max | decode-8 | 270 | 1.019 | 1.046 | 1.072 | 10 |
| 256 | all_max | prefill-2048 | 270 | 1.006 | 1.020 | 1.043 | 0 |
| 256 | all_max | prefill-8192 | 270 | 1.009 | 1.021 | 1.029 | 0 |
| 256 | skew_low | decode-1 | 270 | 1.004 | 1.070 | 1.120 | 31 |
| 256 | skew_low | decode-128 | 270 | 0.862 | 1.026 | 1.084 | 3 |
| 256 | skew_low | decode-256 | 270 | 0.752 | 0.994 | 1.039 | 0 |
| 256 | skew_low | decode-32 | 270 | 0.925 | 1.039 | 1.070 | 8 |
| 256 | skew_low | decode-8 | 270 | 1.010 | 1.094 | 1.233 | 47 |
| 256 | skew_low | prefill-2048 | 270 | 0.759 | 0.988 | 1.009 | 0 |
| 256 | skew_low | prefill-8192 | 270 | 0.611 | 0.815 | 0.851 | 0 |
| 256 | uniform | decode-1 | 270 | 1.024 | 1.424 | 1.761 | 54 |
| 256 | uniform | decode-128 | 270 | 0.910 | 1.018 | 1.048 | 0 |
| 256 | uniform | decode-256 | 270 | 0.829 | 1.016 | 1.094 | 4 |
| 256 | uniform | decode-32 | 270 | 0.950 | 1.035 | 1.057 | 1 |
| 256 | uniform | decode-8 | 270 | 1.001 | 1.084 | 1.135 | 45 |
| 256 | uniform | prefill-2048 | 270 | 0.736 | 0.916 | 1.037 | 0 |
| 256 | uniform | prefill-8192 | 270 | 0.613 | 0.690 | 0.709 | 0 |

### C4. The 25 batches where rf2_ma_splitk is slowest relative to rf1_ma

times in us (median of 7 x 20 graph replays).

| splitk / rf1 | batch | rf1_ma us | rf2_ma_splitk us | rf2_ma_widths us | rf2_ma_bucketed us |
|---|---|---|---|---|---|
| 1.824 | r64 s2 q_o decode-1 N=1 uniform uniform | 4.4 | 7.9 | 7.8 | 7.5 |
| 1.761 | r256 s0 gate_up decode-1 N=256 uniform uniform | 4.5 | 7.9 | 7.8 | 8.0 |
| 1.713 | r64 s2 gate_up7 decode-1 N=256 uniform uniform | 5.5 | 9.5 | 9.0 | 9.4 |
| 1.706 | r256 s1 gate_up7 decode-1 N=64 uniform uniform | 5.2 | 8.9 | 8.9 | 8.6 |
| 1.674 | r256 s0 k_v decode-1 N=1 uniform uniform | 4.4 | 7.4 | 7.8 | 7.7 |
| 1.673 | r64 s0 kv7 decode-1 N=1 uniform uniform | 5.0 | 8.4 | 8.6 | 8.0 |
| 1.634 | r128 s2 down decode-1 N=1 uniform uniform | 5.7 | 9.4 | 9.0 | 9.1 |
| 1.620 | r256 s2 q7_o decode-1 N=256 uniform uniform | 5.5 | 9.0 | 8.7 | 9.2 |
| 1.611 | r128 s0 4096x4096 decode-1 N=256 uniform uniform | 5.5 | 8.9 | 8.7 | 8.4 |
| 1.607 | r256 s2 gate_up7 decode-1 N=64 uniform uniform | 6.0 | 9.6 | 9.3 | 8.9 |
| 1.592 | r64 s1 q_o decode-1 N=1 uniform uniform | 6.1 | 9.8 | 9.6 | 9.1 |
| 1.590 | r128 s2 q7_o decode-1 N=1 uniform uniform | 5.4 | 8.6 | 9.2 | 8.8 |
| 1.589 | r256 s2 q7_o decode-1 N=1 uniform uniform | 5.5 | 8.7 | 8.4 | 8.4 |
| 1.578 | r256 s2 4096x4096 decode-1 N=256 uniform uniform | 5.6 | 8.8 | 8.5 | 8.8 |
| 1.567 | r128 s0 down decode-1 N=1 uniform uniform | 5.3 | 8.3 | 8.5 | 8.6 |
| 1.523 | r128 s1 down decode-1 N=1 uniform uniform | 7.8 | 11.9 | 11.4 | 11.4 |
| 1.514 | r256 s1 q7_o decode-1 N=1 uniform uniform | 7.5 | 11.3 | 11.1 | 10.5 |
| 1.513 | r256 s2 gate_up7 decode-1 N=16 uniform uniform | 6.1 | 9.2 | 8.8 | 8.8 |
| 1.509 | r256 s1 gate_up7 decode-1 N=16 uniform uniform | 5.9 | 9.0 | 8.9 | 8.4 |
| 1.496 | r64 s1 gate_up7 decode-1 N=256 uniform uniform | 6.0 | 9.0 | 8.9 | 8.4 |
| 1.492 | r128 s2 gate_up7 decode-1 N=64 uniform uniform | 6.2 | 9.3 | 9.2 | 9.1 |
| 1.482 | r256 s1 4096x4096 decode-1 N=256 uniform uniform | 5.7 | 8.5 | 9.1 | 8.9 |
| 1.478 | r256 s1 down7 decode-1 N=64 uniform uniform | 8.2 | 12.2 | 11.8 | 11.8 |
| 1.442 | r256 s1 q7_o decode-1 N=256 uniform uniform | 6.1 | 8.9 | 9.0 | 8.9 |
| 1.442 | r128 s1 q7_o decode-1 N=1 uniform uniform | 7.9 | 11.4 | 11.4 | 10.8 |

### C5. v1 loss patterns: batches > 5% slower than the baseline, v1 rf1_ma vs final

slower count / batches in the pattern, and the gmean (min) speedup.

| r_max | pattern | baseline | v1 rf1_ma slower | v1 gmean | final rf1_ma slower | final gmean | final splitk slower | splitk gmean |
|---|---|---|---|---|---|---|---|---|
| 64 | wide gate_up, 1-4 adapters, all_max | b3_multi | 6/168 | 1.47x (min 0.91) | 8/168 | 1.37x (min 0.88) | 10/168 | 1.35x (min 0.87) |
| 64 | any shape, all >5%-slower batches | b3_multi | 6/5670 | 2.45x (min 0.91) | 8/5670 | 2.29x (min 0.88) | 12/5670 | 2.29x (min 0.87) |
| 64 | decode-1/8, all mixes | b4_multi_copies | 40/1620 | 1.18x (min 0.89) | 395/1620 | 1.06x (min 0.78) | 527/1620 | 1.03x (min 0.75) |
| 64 | decode-1/8, all mixes | b4_multi_shared | 40/1620 | 1.22x (min 0.90) | 355/1620 | 1.10x (min 0.77) | 473/1620 | 1.07x (min 0.77) |
| 64 | decode-1/8, all_max | b4_multi_copies | 30/540 | 1.07x (min 0.91) | 297/540 | 0.96x (min 0.79) | 367/540 | 0.92x (min 0.75) |
| 64 | decode-1/8, all_max | b4_multi_shared | 30/540 | 1.08x (min 0.91) | 279/540 | 0.97x (min 0.77) | 352/540 | 0.93x (min 0.77) |
| 64 | any shape, all >5%-slower batches | b1_multi | 0/5670 | 8.50x (min 1.68) | 0/5670 | 7.94x (min 1.56) | 0/5670 | 7.94x (min 1.54) |
| 128 | wide gate_up, 1-4 adapters, all_max | b3_multi | 55/168 | 1.15x (min 0.49) | 51/168 | 1.16x (min 0.54) | 59/168 | 1.10x (min 0.49) |
| 128 | any shape, all >5%-slower batches | b3_multi | 103/5670 | 2.66x (min 0.49) | 68/5670 | 2.58x (min 0.54) | 83/5670 | 2.68x (min 0.49) |
| 128 | decode-1/8, all mixes | b4_multi_copies | 355/1440 | 1.16x (min 0.69) | 478/1440 | 1.07x (min 0.64) | 520/1440 | 1.05x (min 0.62) |
| 128 | decode-1/8, all mixes | b4_multi_shared | 332/1440 | 1.24x (min 0.70) | 424/1440 | 1.13x (min 0.64) | 469/1440 | 1.11x (min 0.62) |
| 128 | decode-1/8, all_max | b4_multi_copies | 303/480 | 0.94x (min 0.70) | 350/480 | 0.89x (min 0.64) | 357/480 | 0.87x (min 0.62) |
| 128 | decode-1/8, all_max | b4_multi_shared | 297/480 | 0.94x (min 0.70) | 341/480 | 0.89x (min 0.64) | 349/480 | 0.87x (min 0.62) |
| 128 | any shape, all >5%-slower batches | b1_multi | 0/5670 | 6.25x (min 1.30) | 0/5670 | 6.08x (min 1.31) | 0/5670 | 6.32x (min 1.28) |
| 256 | wide gate_up, 1-4 adapters, all_max | b3_multi | 105/168 | 0.83x (min 0.28) | 108/168 | 0.78x (min 0.27) | 108/168 | 0.77x (min 0.27) |
| 256 | any shape, all >5%-slower batches | b3_multi | 496/5670 | 2.58x (min 0.28) | 500/5670 | 2.48x (min 0.27) | 389/5670 | 2.77x (min 0.27) |
| 256 | decode-1/8, all mixes | b4_multi_copies | 415/1440 | 1.19x (min 0.49) | 464/1440 | 1.10x (min 0.49) | 476/1440 | 1.09x (min 0.47) |
| 256 | decode-1/8, all mixes | b4_multi_shared | 381/1440 | 1.33x (min 0.50) | 424/1440 | 1.22x (min 0.48) | 434/1440 | 1.21x (min 0.47) |
| 256 | decode-1/8, all_max | b4_multi_copies | 335/480 | 0.83x (min 0.49) | 349/480 | 0.79x (min 0.49) | 352/480 | 0.77x (min 0.47) |
| 256 | decode-1/8, all_max | b4_multi_shared | 327/480 | 0.83x (min 0.50) | 349/480 | 0.79x (min 0.48) | 351/480 | 0.77x (min 0.47) |
| 256 | any shape, all >5%-slower batches | b1_multi | 224/5670 | 3.78x (min 0.67) | 252/5670 | 3.63x (min 0.66) | 156/5670 | 4.05x (min 0.66) |

### C6. Worst 5 batches per (impl, baseline), final kernels

speedup < 1 = impl slower.

| impl | baseline | speedup | batch | impl us | baseline us |
|---|---|---|---|---|---|
| rf1_ma | b3_multi | 0.27x | r256 s1 gate_up7 decode-256 N=1 uniform all_max | 207.7 | 57.1 |
| rf1_ma | b3_multi | 0.28x | r256 s0 gate_up7 decode-256 N=1 uniform all_max | 207.5 | 57.2 |
| rf1_ma | b3_multi | 0.28x | r256 s0 gate_up7 decode-256 N=1 zipf all_max | 207.7 | 57.4 |
| rf1_ma | b3_multi | 0.28x | r256 s2 gate_up7 decode-256 N=1 zipf all_max | 207.6 | 57.4 |
| rf1_ma | b3_multi | 0.28x | r256 s1 gate_up7 decode-256 N=1 zipf all_max | 207.9 | 57.6 |
| rf1_ma | b4_multi_shared | 0.48x | r256 s1 down7 decode-1 N=64 uniform all_max | 40.8 | 19.7 |
| rf1_ma | b4_multi_shared | 0.49x | r256 s1 down7 decode-1 N=256 zipf all_max | 41.5 | 20.2 |
| rf1_ma | b4_multi_shared | 0.49x | r256 s1 down7 decode-1 N=1 uniform all_max | 40.9 | 19.9 |
| rf1_ma | b4_multi_shared | 0.49x | r256 s1 down7 decode-1 N=4 zipf all_max | 41.5 | 20.2 |
| rf1_ma | b4_multi_shared | 0.49x | r256 s0 down7 decode-1 N=256 zipf all_max | 41.0 | 20.0 |
| rf1_ma | b1_multi | 0.66x | r256 s0 gate_up7 decode-256 N=1 zipf uniform | 207.2 | 137.7 |
| rf1_ma | b1_multi | 0.67x | r256 s1 gate_up7 decode-256 N=1 uniform uniform | 208.5 | 138.8 |
| rf1_ma | b1_multi | 0.67x | r256 s1 gate_up7 decode-256 N=1 zipf uniform | 208.2 | 138.8 |
| rf1_ma | b1_multi | 0.67x | r256 s0 gate_up7 decode-256 N=1 uniform uniform | 207.1 | 138.2 |
| rf1_ma | b1_multi | 0.67x | r256 s0 gate_up7 decode-256 N=1 zipf all_max | 207.7 | 138.6 |
| rf2_ma_splitk | b3_multi | 0.27x | r256 s1 gate_up7 decode-256 N=1 uniform all_max | 209.8 | 57.1 |
| rf2_ma_splitk | b3_multi | 0.27x | r256 s0 gate_up7 decode-256 N=1 uniform all_max | 209.4 | 57.2 |
| rf2_ma_splitk | b3_multi | 0.27x | r256 s2 gate_up7 decode-256 N=1 zipf all_max | 209.6 | 57.4 |
| rf2_ma_splitk | b3_multi | 0.27x | r256 s1 gate_up7 decode-256 N=1 zipf all_max | 210.1 | 57.6 |
| rf2_ma_splitk | b3_multi | 0.27x | r256 s0 gate_up7 decode-256 N=1 zipf all_max | 209.5 | 57.4 |
| rf2_ma_splitk | b4_multi_shared | 0.47x | r256 s1 down7 decode-1 N=64 uniform all_max | 42.0 | 19.7 |
| rf2_ma_splitk | b4_multi_shared | 0.48x | r256 s1 down7 decode-1 N=256 zipf all_max | 42.2 | 20.2 |
| rf2_ma_splitk | b4_multi_shared | 0.48x | r256 s1 down7 decode-1 N=1 uniform all_max | 41.5 | 19.9 |
| rf2_ma_splitk | b4_multi_shared | 0.48x | r256 s0 down decode-1 N=256 zipf all_max | 22.6 | 10.9 |
| rf2_ma_splitk | b4_multi_shared | 0.48x | r256 s1 down7 decode-1 N=4 zipf all_max | 42.0 | 20.2 |
| rf2_ma_splitk | b1_multi | 0.66x | r256 s0 gate_up7 decode-256 N=1 zipf all_max | 209.5 | 138.6 |
| rf2_ma_splitk | b1_multi | 0.66x | r256 s1 gate_up7 decode-256 N=1 zipf all_max | 210.1 | 139.2 |
| rf2_ma_splitk | b1_multi | 0.66x | r256 s0 gate_up7 decode-256 N=1 uniform all_max | 209.4 | 138.8 |
| rf2_ma_splitk | b1_multi | 0.66x | r256 s2 gate_up7 decode-256 N=1 uniform all_max | 209.4 | 138.8 |
| rf2_ma_splitk | b1_multi | 0.66x | r256 s2 gate_up7 decode-256 N=1 zipf all_max | 209.6 | 139.1 |

### C7. Kernel time, final run / v1 run, same batch

time(final impl) / time(v1 impl); < 1 = faster now. rf1_ma_legacy and baselines are the drift checks (same code in both runs, so they should be ~1.00).

| r_max | phase | final rf1_ma / v1 rf1_ma | final splitk / v1 rf1_ma | final legacy / v1 rf1_ma | B3 final / v1 | B4 shared final / v1 |
|---|---|---|---|---|---|---|
| 64 | decode | 1.083 (p5 1.01, p95 1.18) | 1.097 (p5 0.98, p95 1.23) | 1.003 (p5 0.95, p95 1.06) | 1.002 (p5 0.95, p95 1.06) | 1.002 (p5 0.96, p95 1.05) |
| 64 | prefill | 1.041 (p5 1.01, p95 1.10) | 1.010 (p5 0.94, p95 1.08) | 1.000 (p5 0.98, p95 1.02) | 1.000 (p5 0.98, p95 1.02) | 1.000 (p5 0.99, p95 1.01) |
| 128 | decode | 1.058 (p5 0.94, p95 1.16) | 1.048 (p5 0.90, p95 1.20) | 1.001 (p5 0.95, p95 1.05) | 1.000 (p5 0.95, p95 1.05) | 0.999 (p5 0.96, p95 1.04) |
| 128 | prefill | 0.958 (p5 0.84, p95 1.04) | 0.858 (p5 0.63, p95 1.04) | 1.001 (p5 0.98, p95 1.02) | 0.999 (p5 0.98, p95 1.02) | 0.999 (p5 0.99, p95 1.01) |
| 256 | decode | 1.062 (p5 1.00, p95 1.16) | 1.012 (p5 0.76, p95 1.18) | 1.002 (p5 0.96, p95 1.04) | 1.002 (p5 0.96, p95 1.05) | 1.001 (p5 0.97, p95 1.04) |
| 256 | prefill | 0.995 (p5 0.85, p95 1.05) | 0.769 (p5 0.52, p95 1.06) | 1.002 (p5 0.99, p95 1.02) | 1.001 (p5 0.99, p95 1.01) | 1.000 (p5 0.99, p95 1.01) |

### C8. Fraction of 1.935 TB/s (ideal bytes / time), 4096x4096, 16 adapters, uniform

gmean over 3 seeds.

| r_max | tokens | rf1_ma | rf2_ma_splitk | rf2_ma_widths | rf2_ma_bucketed | rf1_ma_legacy | b3_multi | b4_multi_shared |
|---|---|---|---|---|---|---|---|---|
| 64 | decode-32 | 25% | 25% | 24% | 21% | 27% | 6% | 16% |
| 64 | decode-128 | 35% | 36% | 34% | 29% | 37% | 7% | 13% |
| 64 | decode-256 | 39% | 39% | 35% | 35% | 40% | 7% | 9% |
| 64 | prefill-2048 | 52% | 54% | 54% | 52% | 53% | 28% | 3% |
| 64 | prefill-8192 | 63% | 67% | 66% | 67% | 64% | 22% | 3% |
| 128 | decode-32 | 30% | 31% | 32% | 22% | 31% | 7% | 17% |
| 128 | decode-128 | 38% | 40% | 38% | 27% | 40% | 7% | 12% |
| 128 | decode-256 | 39% | 40% | 35% | 28% | 40% | 6% | 8% |
| 128 | prefill-2048 | 35% | 43% | 43% | 36% | 34% | 20% | 2% |
| 128 | prefill-8192 | 41% | 52% | 51% | 54% | 37% | 14% | 2% |
| 256 | decode-32 | 31% | 34% | 32% | 35% | 32% | 6% | 17% |
| 256 | decode-128 | 39% | 42% | 37% | 46% | 40% | 7% | 10% |
| 256 | decode-256 | 37% | 41% | 32% | 40% | 37% | 6% | 6% |
| 256 | prefill-2048 | 15% | 22% | 22% | 35% | 16% | 13% | 1% |
| 256 | prefill-8192 | 13% | 22% | 21% | 40% | 13% | 8% | 1% |
