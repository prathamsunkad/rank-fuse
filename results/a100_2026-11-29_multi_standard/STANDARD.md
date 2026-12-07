# Standard multi-LoRA benchmark tables (built by build_standard.py)

### S1. Standard multi-LoRA: speedup vs baselines by rank configuration

time(baseline)/time(impl), gmean (min-max) over 9 shapes x 4 Punica distributions x token counts (decode 5, prefill 2) x 3 seeds; slower = batches < 0.95x. best = fastest supported baseline per batch.

| rank_cfg | phase | baseline | rf1_ma | slower | rf2_ma_splitk | slower |
|---|---|---|---|---|---|---|
| fixed_8 | decode | b1_multi | 11.55x (1.64-331.73) | 0/540 | 11.47x (1.61-334.85) | 0/540 |
| fixed_8 | decode | b3_multi | 2.04x (0.94-11.09) | 1/540 | 2.03x (0.98-11.04) | 0/540 |
| fixed_8 | decode | b4_multi_copies | 1.07x (0.64-2.46) | 196/540 | 1.07x (0.64-2.48) | 185/540 |
| fixed_8 | decode | b4_multi_shared | 1.08x (0.66-2.43) | 171/540 | 1.08x (0.66-2.46) | 172/540 |
| fixed_8 | decode | best | 1.06x (0.64-2.43) | 226/540 | 1.05x (0.64-2.46) | 222/540 |
| fixed_8 | prefill | b1_multi | 7.30x (2.54-30.81) | 0/216 | 7.29x (2.48-31.15) | 0/216 |
| fixed_8 | prefill | b3_multi | 1.70x (1.15-3.90) | 0/216 | 1.70x (1.14-3.91) | 0/216 |
| fixed_8 | prefill | b4_multi_copies | 3.48x (2.14-5.16) | 0/216 | 3.47x (2.15-5.16) | 0/216 |
| fixed_8 | prefill | b4_multi_shared | 3.57x (2.13-5.18) | 0/216 | 3.57x (2.08-5.18) | 0/216 |
| fixed_8 | prefill | best | 1.70x (1.15-3.90) | 0/216 | 1.70x (1.14-3.90) | 0/216 |
| fixed_16 | decode | b1_multi | 10.84x (1.64-278.53) | 0/540 | 10.79x (1.60-288.97) | 0/540 |
| fixed_16 | decode | b3_multi | 1.52x (0.92-4.36) | 2/540 | 1.51x (0.94-4.36) | 4/540 |
| fixed_16 | decode | b4_multi_copies | 1.30x (0.91-4.13) | 18/540 | 1.29x (0.89-4.09) | 23/540 |
| fixed_16 | decode | b4_multi_shared | 1.30x (0.89-4.05) | 14/540 | 1.30x (0.88-4.01) | 18/540 |
| fixed_16 | decode | best | 1.20x (0.89-2.77) | 28/540 | 1.19x (0.88-2.75) | 38/540 |
| fixed_16 | prefill | b1_multi | 7.25x (2.50-29.63) | 0/216 | 7.25x (2.49-29.60) | 0/216 |
| fixed_16 | prefill | b3_multi | 1.33x (1.08-2.46) | 0/216 | 1.33x (1.09-2.47) | 0/216 |
| fixed_16 | prefill | b4_multi_copies | 6.87x (3.72-9.97) | 0/216 | 6.87x (3.69-9.97) | 0/216 |
| fixed_16 | prefill | b4_multi_shared | 6.93x (3.66-9.99) | 0/216 | 6.93x (3.67-9.99) | 0/216 |
| fixed_16 | prefill | best | 1.33x (1.08-2.46) | 0/216 | 1.33x (1.09-2.47) | 0/216 |
| fixed_32 | decode | b1_multi | 9.28x (1.55-205.85) | 0/540 | 9.06x (1.49-205.81) | 0/540 |
| fixed_32 | decode | b3_multi | 1.54x (0.94-5.21) | 1/540 | 1.50x (0.90-5.20) | 2/540 |
| fixed_32 | decode | b4_multi_copies | 1.46x (0.83-7.07) | 54/540 | 1.42x (0.79-7.11) | 94/540 |
| fixed_32 | decode | b4_multi_shared | 1.47x (0.80-7.10) | 53/540 | 1.43x (0.79-7.11) | 94/540 |
| fixed_32 | decode | best | 1.20x (0.80-2.73) | 76/540 | 1.17x (0.79-2.71) | 119/540 |
| fixed_32 | prefill | b1_multi | 6.84x (2.32-26.56) | 0/216 | 6.85x (2.28-26.30) | 0/216 |
| fixed_32 | prefill | b3_multi | 1.49x (1.09-3.79) | 0/216 | 1.49x (1.09-3.76) | 0/216 |
| fixed_32 | prefill | b4_multi_copies | 12.78x (6.23-19.42) | 0/216 | 12.79x (6.30-19.37) | 0/216 |
| fixed_32 | prefill | b4_multi_shared | 12.92x (6.32-19.48) | 0/216 | 12.94x (6.39-19.44) | 0/216 |
| fixed_32 | prefill | best | 1.49x (1.09-3.79) | 0/216 | 1.49x (1.09-3.76) | 0/216 |
| fixed_64 | decode | b1_multi | 7.55x (1.61-117.50) | 0/540 | 7.32x (1.57-117.35) | 0/540 |
| fixed_64 | decode | b3_multi | 1.56x (0.90-4.62) | 3/540 | 1.51x (0.88-4.60) | 3/540 |
| fixed_64 | decode | b4_multi_copies | 1.59x (0.81-11.63) | 116/540 | 1.55x (0.74-11.50) | 144/540 |
| fixed_64 | decode | b4_multi_shared | 1.61x (0.74-11.66) | 108/540 | 1.56x (0.74-11.54) | 138/540 |
| fixed_64 | decode | best | 1.18x (0.74-2.92) | 123/540 | 1.14x (0.74-2.90) | 152/540 |
| fixed_64 | prefill | b1_multi | 6.06x (2.13-20.43) | 0/216 | 6.03x (2.13-20.13) | 0/216 |
| fixed_64 | prefill | b3_multi | 1.87x (1.21-6.16) | 0/216 | 1.86x (1.21-6.16) | 0/216 |
| fixed_64 | prefill | b4_multi_copies | 22.10x (10.97-31.93) | 0/216 | 22.00x (10.79-31.52) | 0/216 |
| fixed_64 | prefill | b4_multi_shared | 22.20x (11.31-31.90) | 0/216 | 22.10x (11.09-31.49) | 0/216 |
| fixed_64 | prefill | best | 1.87x (1.21-6.16) | 0/216 | 1.86x (1.21-6.16) | 0/216 |
| fixed_128 | decode | b1_multi | 5.53x (1.32-70.85) | 0/540 | 5.41x (1.27-70.80) | 0/540 |
| fixed_128 | decode | b3_multi | 1.51x (0.49-4.31) | 8/540 | 1.48x (0.45-4.30) | 13/540 |
| fixed_128 | decode | b4_multi_copies | 1.78x (0.66-13.88) | 124/480 | 1.74x (0.65-13.53) | 137/480 |
| fixed_128 | decode | b4_multi_shared | 1.79x (0.62-13.82) | 124/480 | 1.76x (0.63-13.53) | 134/480 |
| fixed_128 | decode | best | 1.17x (0.49-4.31) | 135/540 | 1.15x (0.45-4.30) | 151/540 |
| fixed_128 | prefill | b1_multi | 3.96x (1.63-20.04) | 0/216 | 3.79x (1.61-18.82) | 0/216 |
| fixed_128 | prefill | b3_multi | 1.84x (0.77-10.34) | 15/216 | 1.76x (0.72-10.12) | 21/216 |
| fixed_128 | prefill | b4_multi_copies | 27.68x (20.39-39.92) | 0/192 | 26.52x (19.35-39.05) | 0/192 |
| fixed_128 | prefill | b4_multi_shared | 27.74x (20.73-39.94) | 0/192 | 26.57x (19.74-39.07) | 0/192 |
| fixed_128 | prefill | best | 1.83x (0.77-10.34) | 15/216 | 1.75x (0.72-10.12) | 21/216 |
| mixed_8_16_32_64 | decode | b1_multi | 9.12x (1.58-183.48) | 0/540 | 8.98x (1.50-186.76) | 0/540 |
| mixed_8_16_32_64 | decode | b3_multi | 1.95x (0.90-7.68) | 1/540 | 1.92x (0.90-8.40) | 1/540 |
| mixed_8_16_32_64 | decode | b4_multi_copies | 1.67x (0.79-14.02) | 64/540 | 1.64x (0.76-14.00) | 94/540 |
| mixed_8_16_32_64 | decode | b4_multi_shared | 1.76x (0.76-13.92) | 49/540 | 1.73x (0.73-13.89) | 72/540 |
| mixed_8_16_32_64 | decode | best | 1.34x (0.76-4.03) | 71/540 | 1.32x (0.73-4.50) | 99/540 |
| mixed_8_16_32_64 | prefill | b1_multi | 6.47x (2.18-22.36) | 0/216 | 6.66x (2.17-24.53) | 0/216 |
| mixed_8_16_32_64 | prefill | b3_multi | 2.00x (1.20-6.53) | 0/216 | 2.06x (1.21-7.16) | 0/216 |
| mixed_8_16_32_64 | prefill | b4_multi_copies | 17.39x (7.65-31.61) | 0/216 | 17.90x (8.03-31.19) | 0/216 |
| mixed_8_16_32_64 | prefill | b4_multi_shared | 17.72x (8.18-31.63) | 0/216 | 18.24x (8.36-31.21) | 0/216 |
| mixed_8_16_32_64 | prefill | best | 2.00x (1.20-6.53) | 0/216 | 2.06x (1.21-7.16) | 0/216 |
| mixed_8_16_32_64_128 | decode | b1_multi | 7.56x (1.59-131.44) | 0/540 | 7.60x (1.59-139.07) | 0/540 |
| mixed_8_16_32_64_128 | decode | b3_multi | 2.22x (1.00-7.29) | 0/540 | 2.24x (0.98-8.28) | 0/540 |
| mixed_8_16_32_64_128 | decode | b4_multi_copies | 1.97x (0.75-27.09) | 65/480 | 1.98x (0.75-27.29) | 77/480 |
| mixed_8_16_32_64_128 | decode | b4_multi_shared | 2.14x (0.76-27.30) | 47/480 | 2.15x (0.75-27.50) | 65/480 |
| mixed_8_16_32_64_128 | decode | best | 1.50x (0.75-5.76) | 65/540 | 1.51x (0.75-5.93) | 77/540 |
| mixed_8_16_32_64_128 | prefill | b1_multi | 5.07x (2.11-20.53) | 0/216 | 5.63x (2.10-23.44) | 0/216 |
| mixed_8_16_32_64_128 | prefill | b3_multi | 2.48x (0.95-12.12) | 0/216 | 2.75x (1.21-14.04) | 0/216 |
| mixed_8_16_32_64_128 | prefill | b4_multi_copies | 25.05x (10.62-52.54) | 0/192 | 28.00x (11.97-52.33) | 0/192 |
| mixed_8_16_32_64_128 | prefill | b4_multi_shared | 25.77x (10.93-54.55) | 0/192 | 28.81x (12.32-54.45) | 0/192 |
| mixed_8_16_32_64_128 | prefill | best | 2.45x (0.95-12.12) | 0/216 | 2.72x (1.21-14.04) | 0/216 |

### S2. rf2_ma_splitk speedup by Punica distribution

gmean speedup [batches < 0.95x / batches], all 9 shapes and 3 seeds.

| rank_cfg | dist | phase | vs b1_multi | vs b3_multi | vs b4_multi_copies | vs b4_multi_shared | vs best |
|---|---|---|---|---|---|---|---|
| fixed_8 | distinct | decode | 27.39 [0/135] | 2.77 [0/135] | 0.91 [93/135] | 0.91 [82/135] | 0.90 [98/135] |
| fixed_8 | distinct | prefill | 13.42 [0/54] | 2.30 [0/54] | 3.51 [0/54] | 3.69 [0/54] | 2.30 [0/54] |
| fixed_8 | uniform | decode | 14.23 [0/135] | 1.83 [0/135] | 1.13 [37/135] | 1.15 [36/135] | 1.12 [47/135] |
| fixed_8 | uniform | prefill | 6.30 [0/54] | 1.53 [0/54] | 3.44 [0/54] | 3.49 [0/54] | 1.53 [0/54] |
| fixed_8 | skewed | decode | 15.64 [0/135] | 2.07 [0/135] | 1.06 [33/135] | 1.07 [30/135] | 1.05 [45/135] |
| fixed_8 | skewed | prefill | 7.45 [0/54] | 1.70 [0/54] | 3.48 [0/54] | 3.55 [0/54] | 1.70 [0/54] |
| fixed_8 | identical | decode | 2.84 [0/135] | 1.60 [0/135] | 1.19 [22/135] | 1.20 [24/135] | 1.15 [32/135] |
| fixed_8 | identical | prefill | 4.49 [0/54] | 1.39 [0/54] | 3.46 [0/54] | 3.54 [0/54] | 1.39 [0/54] |
| fixed_16 | distinct | decode | 23.91 [0/135] | 1.72 [0/135] | 1.04 [8/135] | 1.06 [3/135] | 1.03 [11/135] |
| fixed_16 | distinct | prefill | 13.12 [0/54] | 1.71 [0/54] | 6.77 [0/54] | 7.04 [0/54] | 1.71 [0/54] |
| fixed_16 | uniform | decode | 13.69 [0/135] | 1.44 [0/135] | 1.39 [5/135] | 1.40 [6/135] | 1.27 [7/135] |
| fixed_16 | uniform | prefill | 6.31 [0/54] | 1.21 [0/54] | 6.88 [0/54] | 6.95 [0/54] | 1.21 [0/54] |
| fixed_16 | skewed | decode | 14.61 [0/135] | 1.52 [0/135] | 1.27 [7/135] | 1.27 [6/135] | 1.24 [11/135] |
| fixed_16 | skewed | prefill | 7.42 [0/54] | 1.32 [0/54] | 6.87 [0/54] | 6.91 [0/54] | 1.32 [0/54] |
| fixed_16 | identical | decode | 2.83 [0/135] | 1.37 [4/135] | 1.51 [3/135] | 1.50 [3/135] | 1.24 [9/135] |
| fixed_16 | identical | prefill | 4.50 [0/54] | 1.16 [0/54] | 6.97 [0/54] | 6.81 [0/54] | 1.16 [0/54] |
| fixed_32 | distinct | decode | 18.30 [0/135] | 1.86 [0/135] | 1.06 [20/135] | 1.08 [23/135] | 1.05 [28/135] |
| fixed_32 | distinct | prefill | 12.03 [0/54] | 1.93 [0/54] | 12.28 [0/54] | 12.55 [0/54] | 1.93 [0/54] |
| fixed_32 | uniform | decode | 11.92 [0/135] | 1.37 [0/135] | 1.58 [25/135] | 1.59 [27/135] | 1.20 [31/135] |
| fixed_32 | uniform | prefill | 5.99 [0/54] | 1.35 [0/54] | 12.97 [0/54] | 13.06 [0/54] | 1.35 [0/54] |
| fixed_32 | skewed | decode | 12.08 [0/135] | 1.50 [0/135] | 1.36 [25/135] | 1.38 [23/135] | 1.25 [30/135] |
| fixed_32 | skewed | prefill | 7.02 [0/54] | 1.47 [0/54] | 12.87 [0/54] | 12.99 [0/54] | 1.47 [0/54] |
| fixed_32 | identical | decode | 2.55 [0/135] | 1.32 [2/135] | 1.78 [24/135] | 1.79 [21/135] | 1.18 [30/135] |
| fixed_32 | identical | prefill | 4.35 [0/54] | 1.30 [0/54] | 13.08 [0/54] | 13.16 [0/54] | 1.30 [0/54] |
| fixed_64 | distinct | decode | 13.38 [0/135] | 1.87 [0/135] | 1.03 [47/135] | 1.05 [39/135] | 1.03 [48/135] |
| fixed_64 | distinct | prefill | 10.18 [0/54] | 2.38 [0/54] | 20.36 [0/54] | 20.58 [0/54] | 2.38 [0/54] |
| fixed_64 | uniform | decode | 9.86 [0/135] | 1.35 [0/135] | 1.78 [33/135] | 1.79 [34/135] | 1.14 [34/135] |
| fixed_64 | uniform | prefill | 5.34 [0/54] | 1.73 [0/54] | 22.57 [0/54] | 22.68 [0/54] | 1.73 [0/54] |
| fixed_64 | skewed | decode | 9.60 [0/135] | 1.55 [0/135] | 1.45 [36/135] | 1.46 [36/135] | 1.24 [38/135] |
| fixed_64 | skewed | prefill | 6.18 [0/54] | 1.86 [0/54] | 22.20 [0/54] | 22.28 [0/54] | 1.86 [0/54] |
| fixed_64 | identical | decode | 2.27 [0/135] | 1.34 [3/135] | 2.14 [28/135] | 2.14 [29/135] | 1.16 [32/135] |
| fixed_64 | identical | prefill | 3.93 [0/54] | 1.58 [0/54] | 22.97 [0/54] | 22.95 [0/54] | 1.58 [0/54] |
| fixed_128 | distinct | decode | 9.02 [0/135] | 1.91 [0/135] | 1.04 [41/120] | 1.06 [38/120] | 1.12 [41/135] |
| fixed_128 | distinct | prefill | 6.62 [0/54] | 2.40 [0/54] | 25.32 [0/48] | 25.43 [0/48] | 2.40 [0/54] |
| fixed_128 | uniform | decode | 7.44 [0/135] | 1.30 [0/135] | 2.08 [33/120] | 2.09 [34/120] | 1.11 [34/135] |
| fixed_128 | uniform | prefill | 3.35 [0/54] | 1.63 [6/54] | 27.10 [0/48] | 27.17 [0/48] | 1.63 [6/54] |
| fixed_128 | skewed | decode | 7.00 [0/135] | 1.53 [0/135] | 1.59 [33/120] | 1.61 [33/120] | 1.26 [33/135] |
| fixed_128 | skewed | prefill | 3.87 [0/54] | 1.80 [3/54] | 26.85 [0/48] | 26.89 [0/48] | 1.80 [3/54] |
| fixed_128 | identical | decode | 1.83 [0/135] | 1.26 [13/135] | 2.68 [30/120] | 2.67 [29/120] | 1.09 [43/135] |
| fixed_128 | identical | prefill | 2.42 [0/54] | 1.37 [12/54] | 26.83 [0/48] | 26.84 [0/48] | 1.34 [12/54] |
| mixed_8_16_32_64 | distinct | decode | 18.15 [0/135] | 2.68 [0/135] | 1.16 [26/135] | 1.29 [18/135] | 1.16 [26/135] |
| mixed_8_16_32_64 | distinct | prefill | 11.60 [0/54] | 2.70 [0/54] | 16.17 [0/54] | 16.62 [0/54] | 2.70 [0/54] |
| mixed_8_16_32_64 | uniform | decode | 11.75 [0/135] | 1.66 [0/135] | 1.82 [26/135] | 1.91 [18/135] | 1.35 [27/135] |
| mixed_8_16_32_64 | uniform | prefill | 5.80 [0/54] | 1.88 [0/54] | 18.40 [0/54] | 18.75 [0/54] | 1.88 [0/54] |
| mixed_8_16_32_64 | skewed | decode | 12.01 [0/135] | 2.03 [0/135] | 1.61 [26/135] | 1.69 [21/135] | 1.50 [26/135] |
| mixed_8_16_32_64 | skewed | prefill | 6.87 [0/54] | 2.06 [0/54] | 18.31 [0/54] | 18.64 [0/54] | 2.06 [0/54] |
| mixed_8_16_32_64 | identical | decode | 2.53 [0/135] | 1.51 [1/135] | 2.12 [16/135] | 2.16 [15/135] | 1.28 [20/135] |
| mixed_8_16_32_64 | identical | prefill | 4.26 [0/54] | 1.73 [0/54] | 18.85 [0/54] | 19.06 [0/54] | 1.73 [0/54] |
| mixed_8_16_32_64_128 | distinct | decode | 13.98 [0/135] | 3.23 [0/135] | 1.27 [24/120] | 1.46 [18/120] | 1.40 [24/135] |
| mixed_8_16_32_64_128 | distinct | prefill | 9.03 [0/54] | 3.40 [0/54] | 24.69 [0/48] | 25.40 [0/48] | 3.40 [0/54] |
| mixed_8_16_32_64_128 | uniform | decode | 9.89 [0/135] | 1.85 [0/135] | 2.25 [21/120] | 2.43 [18/120] | 1.48 [21/135] |
| mixed_8_16_32_64_128 | uniform | prefill | 4.81 [0/54] | 2.47 [0/54] | 28.02 [0/48] | 28.77 [0/48] | 2.46 [0/54] |
| mixed_8_16_32_64_128 | skewed | decode | 9.95 [0/135] | 2.37 [0/135] | 1.89 [19/120] | 2.05 [18/120] | 1.72 [19/135] |
| mixed_8_16_32_64_128 | skewed | prefill | 5.66 [0/54] | 2.74 [0/54] | 27.32 [0/48] | 28.10 [0/48] | 2.74 [0/54] |
| mixed_8_16_32_64_128 | identical | decode | 2.43 [0/135] | 1.77 [0/135] | 2.89 [13/120] | 2.98 [11/120] | 1.46 [13/135] |
| mixed_8_16_32_64_128 | identical | prefill | 4.10 [0/54] | 2.50 [0/54] | 32.54 [0/48] | 33.54 [0/48] | 2.39 [0/54] |

### S3. rf2_ma_splitk speedup by token count

gmean speedup [batches < 0.95x / batches], all shapes, distributions and seeds.

| rank_cfg | tokens | vs b1_multi | vs b3_multi | vs b4_multi_copies | vs b4_multi_shared | vs best |
|---|---|---|---|---|---|---|
| fixed_8 | decode-1 | 2.15 [0/108] | 1.54 [0/108] | 0.98 [41/108] | 0.98 [35/108] | 0.96 [54/108] |
| fixed_8 | decode-8 | 7.34 [0/108] | 1.56 [0/108] | 0.94 [57/108] | 0.95 [59/108] | 0.93 [73/108] |
| fixed_8 | decode-32 | 14.45 [0/108] | 1.87 [0/108] | 0.97 [46/108] | 0.99 [44/108] | 0.96 [53/108] |
| fixed_8 | decode-128 | 26.05 [0/108] | 2.63 [0/108] | 1.13 [27/108] | 1.15 [27/108] | 1.13 [28/108] |
| fixed_8 | decode-256 | 33.49 [0/108] | 2.89 [0/108] | 1.35 [14/108] | 1.37 [7/108] | 1.32 [14/108] |
| fixed_8 | prefill-2048 | 7.03 [0/108] | 1.56 [0/108] | 2.93 [0/108] | 3.00 [0/108] | 1.56 [0/108] |
| fixed_8 | prefill-8192 | 7.56 [0/108] | 1.85 [0/108] | 4.12 [0/108] | 4.25 [0/108] | 1.85 [0/108] |
| fixed_16 | decode-1 | 2.13 [0/108] | 1.27 [1/108] | 1.03 [9/108] | 1.02 [10/108] | 0.99 [17/108] |
| fixed_16 | decode-8 | 7.16 [0/108] | 1.22 [3/108] | 1.04 [12/108] | 1.04 [8/108] | 1.01 [19/108] |
| fixed_16 | decode-32 | 13.79 [0/108] | 1.45 [0/108] | 1.15 [2/108] | 1.16 [0/108] | 1.11 [2/108] |
| fixed_16 | decode-128 | 23.69 [0/108] | 1.84 [0/108] | 1.57 [0/108] | 1.60 [0/108] | 1.44 [0/108] |
| fixed_16 | decode-256 | 29.30 [0/108] | 1.90 [0/108] | 1.86 [0/108] | 1.88 [0/108] | 1.50 [0/108] |
| fixed_16 | prefill-2048 | 6.99 [0/108] | 1.25 [0/108] | 5.72 [0/108] | 5.79 [0/108] | 1.25 [0/108] |
| fixed_16 | prefill-8192 | 7.52 [0/108] | 1.43 [0/108] | 8.26 [0/108] | 8.28 [0/108] | 1.43 [0/108] |
| fixed_32 | decode-1 | 1.93 [0/108] | 1.28 [0/108] | 0.94 [65/108] | 0.95 [62/108] | 0.93 [77/108] |
| fixed_32 | decode-8 | 6.42 [0/108] | 1.34 [2/108] | 1.02 [25/108] | 1.03 [28/108] | 1.00 [37/108] |
| fixed_32 | decode-32 | 11.51 [0/108] | 1.52 [0/108] | 1.27 [4/108] | 1.28 [4/108] | 1.16 [5/108] |
| fixed_32 | decode-128 | 18.88 [0/108] | 1.69 [0/108] | 1.95 [0/108] | 1.98 [0/108] | 1.43 [0/108] |
| fixed_32 | decode-256 | 22.67 [0/108] | 1.73 [0/108] | 2.42 [0/108] | 2.45 [0/108] | 1.42 [0/108] |
| fixed_32 | prefill-2048 | 6.54 [0/108] | 1.31 [0/108] | 10.53 [0/108] | 10.69 [0/108] | 1.31 [0/108] |
| fixed_32 | prefill-8192 | 7.17 [0/108] | 1.70 [0/108] | 15.55 [0/108] | 15.66 [0/108] | 1.70 [0/108] |
| fixed_64 | decode-1 | 1.79 [0/108] | 1.32 [0/108] | 0.86 [96/108] | 0.85 [97/108] | 0.84 [98/108] |
| fixed_64 | decode-8 | 5.55 [0/108] | 1.37 [0/108] | 1.01 [46/108] | 1.01 [39/108] | 0.98 [48/108] |
| fixed_64 | decode-32 | 9.20 [0/108] | 1.67 [0/108] | 1.43 [2/108] | 1.45 [2/108] | 1.24 [3/108] |
| fixed_64 | decode-128 | 14.28 [0/108] | 1.62 [0/108] | 2.38 [0/108] | 2.41 [0/108] | 1.39 [0/108] |
| fixed_64 | decode-256 | 16.12 [0/108] | 1.61 [3/108] | 3.01 [0/108] | 3.05 [0/108] | 1.35 [3/108] |
| fixed_64 | prefill-2048 | 5.93 [0/108] | 1.59 [0/108] | 18.68 [0/108] | 18.78 [0/108] | 1.59 [0/108] |
| fixed_64 | prefill-8192 | 6.13 [0/108] | 2.19 [0/108] | 25.90 [0/108] | 26.00 [0/108] | 2.19 [0/108] |
| fixed_128 | decode-1 | 1.54 [0/108] | 1.34 [0/108] | 0.76 [96/96] | 0.76 [96/96] | 0.80 [96/108] |
| fixed_128 | decode-8 | 4.36 [0/108] | 1.41 [0/108] | 1.03 [41/96] | 1.04 [38/96] | 1.05 [42/108] |
| fixed_128 | decode-32 | 6.67 [0/108] | 1.70 [0/108] | 1.67 [0/96] | 1.69 [0/96] | 1.38 [0/108] |
| fixed_128 | decode-128 | 9.85 [0/108] | 1.51 [1/108] | 3.12 [0/96] | 3.17 [0/96] | 1.34 [1/108] |
| fixed_128 | decode-256 | 10.59 [0/108] | 1.46 [12/108] | 3.92 [0/96] | 3.99 [0/96] | 1.27 [12/108] |
| fixed_128 | prefill-2048 | 3.80 [0/108] | 1.45 [12/108] | 23.36 [0/96] | 23.42 [0/96] | 1.45 [12/108] |
| fixed_128 | prefill-8192 | 3.79 [0/108] | 2.14 [9/108] | 30.10 [0/96] | 30.16 [0/96] | 2.11 [9/108] |
| mixed_8_16_32_64 | decode-1 | 1.94 [0/108] | 1.50 [0/108] | 0.94 [60/108] | 0.97 [47/108] | 0.94 [61/108] |
| mixed_8_16_32_64 | decode-8 | 6.16 [0/108] | 1.60 [0/108] | 1.07 [31/108] | 1.12 [23/108] | 1.05 [33/108] |
| mixed_8_16_32_64 | decode-32 | 11.61 [0/108] | 2.17 [0/108] | 1.50 [3/108] | 1.60 [2/108] | 1.37 [4/108] |
| mixed_8_16_32_64 | decode-128 | 18.87 [0/108] | 2.20 [0/108] | 2.48 [0/108] | 2.65 [0/108] | 1.70 [0/108] |
| mixed_8_16_32_64 | decode-256 | 22.26 [0/108] | 2.30 [1/108] | 3.15 [0/108] | 3.37 [0/108] | 1.75 [1/108] |
| mixed_8_16_32_64 | prefill-2048 | 6.43 [0/108] | 1.73 [0/108] | 15.13 [0/108] | 15.41 [0/108] | 1.73 [0/108] |
| mixed_8_16_32_64 | prefill-8192 | 6.90 [0/108] | 2.46 [0/108] | 21.18 [0/108] | 21.59 [0/108] | 2.46 [0/108] |
| mixed_8_16_32_64_128 | decode-1 | 1.90 [0/108] | 1.81 [0/108] | 0.95 [49/96] | 0.99 [44/96] | 1.01 [49/108] |
| mixed_8_16_32_64_128 | decode-8 | 5.46 [0/108] | 1.92 [0/108] | 1.14 [26/96] | 1.22 [21/96] | 1.19 [26/108] |
| mixed_8_16_32_64_128 | decode-32 | 9.58 [0/108] | 2.65 [0/108] | 1.85 [2/96] | 2.04 [0/96] | 1.74 [2/108] |
| mixed_8_16_32_64_128 | decode-128 | 14.94 [0/108] | 2.44 [0/108] | 3.45 [0/96] | 3.80 [0/96] | 1.92 [0/108] |
| mixed_8_16_32_64_128 | decode-256 | 17.09 [0/108] | 2.50 [0/108] | 4.49 [0/96] | 4.95 [0/96] | 1.96 [0/108] |
| mixed_8_16_32_64_128 | prefill-2048 | 5.50 [0/108] | 2.23 [0/108] | 24.26 [0/96] | 24.91 [0/96] | 2.22 [0/108] |
| mixed_8_16_32_64_128 | prefill-8192 | 5.77 [0/108] | 3.41 [0/108] | 32.32 [0/96] | 33.31 [0/96] | 3.34 [0/108] |

### S4. rf2_ma_splitk speedup vs the best baseline, by shape and rank configuration

gmean speedup [batches < 0.95x / batches] over 4 distributions, token counts and 3 seeds.

| shape | phase | fixed_8 | fixed_16 | fixed_32 | fixed_64 | fixed_128 | mixed_8_16_32_64 | mixed_8_16_32_64_128 |
|---|---|---|---|---|---|---|---|---|
| 4096x4096 | decode | 1.06 [25/60] | 1.24 [3/60] | 1.21 [7/60] | 1.14 [15/60] | 1.04 [18/60] | 1.36 [9/60] | 1.47 [8/60] |
| 4096x4096 | prefill | 1.80 [0/24] | 1.31 [0/24] | 1.41 [0/24] | 1.69 [0/24] | 1.42 [0/24] | 1.87 [0/24] | 2.34 [0/24] |
| q_o | decode | 0.99 [32/60] | 1.11 [5/60] | 1.06 [23/60] | 1.07 [23/60] | 1.08 [24/60] | 1.19 [18/60] | 1.28 [18/60] |
| q_o | prefill | 1.71 [0/24] | 1.34 [0/24] | 1.58 [0/24] | 2.06 [0/24] | 2.34 [0/24] | 2.32 [0/24] | 3.43 [0/24] |
| k_v | decode | 0.97 [33/60] | 1.09 [7/60] | 1.04 [27/60] | 1.03 [25/60] | 1.70 [0/60] | 1.11 [20/60] | 2.18 [0/60] |
| k_v | prefill | 1.51 [0/24] | 1.38 [0/24] | 1.78 [0/24] | 2.52 [0/24] | 3.47 [0/24] | 2.84 [0/24] | 4.24 [0/24] |
| gate_up | decode | 1.03 [30/60] | 1.18 [8/60] | 1.17 [10/60] | 1.17 [14/60] | 1.13 [17/60] | 1.39 [8/60] | 1.56 [7/60] |
| gate_up | prefill | 1.95 [0/24] | 1.33 [0/24] | 1.40 [0/24] | 1.62 [0/24] | 1.26 [6/24] | 1.77 [0/24] | 2.15 [0/24] |
| down | decode | 1.04 [22/60] | 1.18 [3/60] | 1.16 [19/60] | 1.13 [19/60] | 1.07 [21/60] | 1.25 [12/60] | 1.29 [16/60] |
| down | prefill | 1.52 [0/24] | 1.32 [0/24] | 1.52 [0/24] | 1.92 [0/24] | 2.04 [0/24] | 2.13 [0/24] | 2.97 [0/24] |
| q7_o | decode | 1.08 [17/60] | 1.23 [2/60] | 1.18 [12/60] | 1.13 [16/60] | 1.06 [19/60] | 1.35 [8/60] | 1.46 [8/60] |
| q7_o | prefill | 1.79 [0/24] | 1.32 [0/24] | 1.42 [0/24] | 1.72 [0/24] | 1.47 [0/24] | 1.89 [0/24] | 2.39 [0/24] |
| kv7 | decode | 1.02 [26/60] | 1.14 [5/60] | 1.13 [15/60] | 1.09 [23/60] | 1.04 [24/60] | 1.20 [18/60] | 1.21 [18/60] |
| kv7 | prefill | 1.45 [0/24] | 1.31 [0/24] | 1.58 [0/24] | 2.09 [0/24] | 2.33 [0/24] | 2.32 [0/24] | 3.24 [0/24] |
| gate_up7 | decode | 1.09 [27/60] | 1.26 [1/60] | 1.28 [4/60] | 1.26 [14/60] | 1.17 [16/60] | 1.62 [5/60] | 1.82 [0/60] |
| gate_up7 | prefill | 2.05 [0/24] | 1.33 [0/24] | 1.34 [0/24] | 1.47 [0/24] | 0.91 [15/24] | 1.57 [0/24] | 1.69 [0/24] |
| down7 | decode | 1.19 [10/60] | 1.31 [4/60] | 1.32 [2/60] | 1.26 [3/60] | 1.15 [12/60] | 1.48 [1/60] | 1.55 [2/60] |
| down7 | prefill | 1.59 [0/24] | 1.36 [0/24] | 1.46 [0/24] | 1.90 [0/24] | 1.70 [0/24] | 2.11 [0/24] | 2.87 [0/24] |

### S5. Fastest implementation per batch

Number of batches (9 shapes x 4 distributions x 3 seeds) each implementation is fastest on; last column: which baseline is the best baseline and how often.

| rank_cfg | tokens | batches | rf1_ma | rf2_ma_splitk | b1_multi | b3_multi | b4_multi_copies | b4_multi_shared | best baseline |
|---|---|---|---|---|---|---|---|---|---|
| fixed_8 | decode-1 | 108 | 22 | 11 | 0 | 1 | 39 | 35 | b4_multi_copies:54, b4_multi_shared:53, b3_multi:1 |
| fixed_8 | decode-8 | 108 | 10 | 6 | 0 | 0 | 52 | 40 | b4_multi_copies:61, b4_multi_shared:47 |
| fixed_8 | decode-32 | 108 | 27 | 19 | 0 | 0 | 42 | 20 | b4_multi_copies:70, b4_multi_shared:34, b3_multi:4 |
| fixed_8 | decode-128 | 108 | 43 | 35 | 0 | 0 | 17 | 13 | b4_multi_copies:72, b4_multi_shared:33, b3_multi:3 |
| fixed_8 | decode-256 | 108 | 46 | 38 | 0 | 0 | 23 | 1 | b4_multi_copies:77, b4_multi_shared:21, b3_multi:10 |
| fixed_8 | prefill-2048 | 108 | 63 | 45 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_8 | prefill-8192 | 108 | 60 | 48 | 0 | 0 | 0 | 0 | b3_multi:105, b4_multi_copies:3 |
| fixed_16 | decode-1 | 108 | 40 | 33 | 0 | 1 | 16 | 18 | b4_multi_shared:54, b4_multi_copies:42, b3_multi:12 |
| fixed_16 | decode-8 | 108 | 34 | 35 | 0 | 4 | 20 | 15 | b4_multi_copies:50, b4_multi_shared:46, b3_multi:12 |
| fixed_16 | decode-32 | 108 | 67 | 32 | 0 | 0 | 9 | 0 | b4_multi_copies:62, b4_multi_shared:27, b3_multi:19 |
| fixed_16 | decode-128 | 108 | 52 | 50 | 0 | 0 | 5 | 1 | b4_multi_copies:56, b3_multi:32, b4_multi_shared:17, b1_multi:3 |
| fixed_16 | decode-256 | 108 | 55 | 53 | 0 | 0 | 0 | 0 | b3_multi:53, b4_multi_copies:46, b4_multi_shared:6, b1_multi:3 |
| fixed_16 | prefill-2048 | 108 | 62 | 46 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_16 | prefill-8192 | 108 | 62 | 46 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_32 | decode-1 | 108 | 27 | 3 | 0 | 0 | 40 | 38 | b4_multi_copies:56, b4_multi_shared:46, b3_multi:6 |
| fixed_32 | decode-8 | 108 | 51 | 9 | 0 | 3 | 22 | 23 | b4_multi_copies:62, b4_multi_shared:38, b3_multi:8 |
| fixed_32 | decode-32 | 108 | 75 | 23 | 0 | 0 | 8 | 2 | b4_multi_copies:56, b3_multi:34, b4_multi_shared:18 |
| fixed_32 | decode-128 | 108 | 94 | 14 | 0 | 0 | 0 | 0 | b3_multi:71, b4_multi_copies:31, b4_multi_shared:3, b1_multi:3 |
| fixed_32 | decode-256 | 108 | 85 | 23 | 0 | 0 | 0 | 0 | b3_multi:78, b4_multi_copies:22, b4_multi_shared:5, b1_multi:3 |
| fixed_32 | prefill-2048 | 108 | 49 | 59 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_32 | prefill-8192 | 108 | 67 | 41 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_64 | decode-1 | 108 | 12 | 0 | 0 | 0 | 42 | 54 | b4_multi_shared:58, b4_multi_copies:50 |
| fixed_64 | decode-8 | 108 | 56 | 2 | 0 | 1 | 36 | 13 | b4_multi_copies:61, b4_multi_shared:38, b3_multi:9 |
| fixed_64 | decode-32 | 108 | 87 | 14 | 0 | 0 | 4 | 3 | b4_multi_copies:53, b3_multi:40, b4_multi_shared:15 |
| fixed_64 | decode-128 | 108 | 86 | 22 | 0 | 0 | 0 | 0 | b3_multi:78, b4_multi_copies:26, b1_multi:3, b4_multi_shared:1 |
| fixed_64 | decode-256 | 108 | 78 | 27 | 0 | 3 | 0 | 0 | b3_multi:78, b4_multi_copies:24, b4_multi_shared:3, b1_multi:3 |
| fixed_64 | prefill-2048 | 108 | 55 | 53 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_64 | prefill-8192 | 108 | 90 | 18 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_128 | decode-1 | 108 | 15 | 0 | 0 | 0 | 52 | 41 | b4_multi_copies:52, b4_multi_shared:44, b3_multi:12 |
| fixed_128 | decode-8 | 108 | 46 | 13 | 0 | 0 | 36 | 13 | b4_multi_copies:61, b3_multi:25, b4_multi_shared:22 |
| fixed_128 | decode-32 | 108 | 72 | 28 | 0 | 2 | 6 | 0 | b3_multi:59, b4_multi_copies:43, b4_multi_shared:5, b1_multi:1 |
| fixed_128 | decode-128 | 108 | 78 | 28 | 0 | 2 | 0 | 0 | b3_multi:81, b4_multi_copies:24, b1_multi:3 |
| fixed_128 | decode-256 | 108 | 75 | 19 | 0 | 14 | 0 | 0 | b3_multi:81, b4_multi_copies:24, b1_multi:3 |
| fixed_128 | prefill-2048 | 108 | 91 | 6 | 0 | 11 | 0 | 0 | b3_multi:108 |
| fixed_128 | prefill-8192 | 108 | 100 | 0 | 0 | 8 | 0 | 0 | b3_multi:105, b1_multi:3 |
| mixed_8_16_32_64 | decode-1 | 108 | 37 | 9 | 0 | 0 | 46 | 16 | b4_multi_copies:83, b4_multi_shared:25 |
| mixed_8_16_32_64 | decode-8 | 108 | 53 | 20 | 0 | 0 | 27 | 8 | b4_multi_copies:84, b4_multi_shared:18, b3_multi:6 |
| mixed_8_16_32_64 | decode-32 | 108 | 69 | 33 | 0 | 0 | 5 | 1 | b4_multi_copies:72, b3_multi:29, b4_multi_shared:7 |
| mixed_8_16_32_64 | decode-128 | 108 | 57 | 51 | 0 | 0 | 0 | 0 | b3_multi:65, b4_multi_copies:40, b1_multi:3 |
| mixed_8_16_32_64 | decode-256 | 108 | 23 | 84 | 0 | 1 | 0 | 0 | b3_multi:70, b4_multi_copies:35, b1_multi:3 |
| mixed_8_16_32_64 | prefill-2048 | 108 | 27 | 81 | 0 | 0 | 0 | 0 | b3_multi:108 |
| mixed_8_16_32_64 | prefill-8192 | 108 | 27 | 81 | 0 | 0 | 0 | 0 | b3_multi:108 |
| mixed_8_16_32_64_128 | decode-1 | 108 | 52 | 12 | 0 | 0 | 34 | 10 | b4_multi_copies:81, b4_multi_shared:15, b3_multi:12 |
| mixed_8_16_32_64_128 | decode-8 | 108 | 42 | 37 | 0 | 0 | 26 | 3 | b4_multi_copies:86, b3_multi:16, b4_multi_shared:6 |
| mixed_8_16_32_64_128 | decode-32 | 108 | 42 | 63 | 0 | 0 | 3 | 0 | b4_multi_copies:64, b3_multi:43, b1_multi:1 |
| mixed_8_16_32_64_128 | decode-128 | 108 | 26 | 82 | 0 | 0 | 0 | 0 | b3_multi:71, b4_multi_copies:33, b1_multi:4 |
| mixed_8_16_32_64_128 | decode-256 | 108 | 17 | 90 | 0 | 1 | 0 | 0 | b3_multi:76, b4_multi_copies:29, b1_multi:3 |
| mixed_8_16_32_64_128 | prefill-2048 | 108 | 26 | 82 | 0 | 0 | 0 | 0 | b3_multi:102, b1_multi:6 |
| mixed_8_16_32_64_128 | prefill-8192 | 108 | 20 | 88 | 0 | 0 | 0 | 0 | b3_multi:99, b1_multi:9 |

### S6. Configurations where rf2_ma_splitk is slower than the best baseline

(rank_cfg, dist, shape, tokens) with gmean-over-seeds speedup < 0.95x vs the best baseline: 302 of 1764. Times are gmean microseconds.

| rank_cfg | dist | shape | tokens | speedup | best baseline | splitk us | baseline us |
|---|---|---|---|---|---|---|---|
| fixed_128 | identical | gate_up7 | decode-256 | 0.46 | b3_multi | 90.7 | 41.4 |
| fixed_8 | distinct | gate_up7 | decode-128 | 0.65 | b4_multi_copies | 94.3 | 61.1 |
| fixed_128 | distinct | kv7 | decode-1 | 0.66 | b4_multi_shared | 14.0 | 9.3 |
| fixed_128 | uniform | kv7 | decode-1 | 0.67 | b4_multi_copies | 14.1 | 9.4 |
| fixed_128 | skewed | kv7 | decode-1 | 0.67 | b4_multi_shared | 14.1 | 9.4 |
| fixed_128 | identical | kv7 | decode-1 | 0.67 | b4_multi_copies | 14.3 | 9.7 |
| fixed_128 | skewed | 4096x4096 | decode-1 | 0.68 | b4_multi_shared | 14.9 | 10.1 |
| fixed_128 | uniform | 4096x4096 | decode-1 | 0.70 | b4_multi_shared | 14.8 | 10.4 |
| fixed_128 | identical | 4096x4096 | decode-1 | 0.70 | b4_multi_shared | 14.8 | 10.3 |
| fixed_8 | distinct | gate_up | decode-128 | 0.71 | b4_multi_copies | 30.6 | 21.7 |
| fixed_128 | distinct | 4096x4096 | decode-1 | 0.72 | b4_multi_copies | 14.8 | 10.6 |
| fixed_128 | distinct | q_o | decode-1 | 0.72 | b4_multi_shared | 11.6 | 8.3 |
| fixed_128 | distinct | down | decode-1 | 0.72 | b4_multi_copies | 14.2 | 10.3 |
| fixed_128 | skewed | down | decode-1 | 0.72 | b4_multi_shared | 14.2 | 10.2 |
| fixed_128 | identical | down | decode-1 | 0.72 | b4_multi_copies | 14.2 | 10.1 |
| fixed_128 | skewed | q7_o | decode-1 | 0.72 | b4_multi_copies | 14.4 | 10.3 |
| fixed_128 | identical | gate_up7 | prefill-2048 | 0.72 | b3_multi | 297.8 | 215.3 |
| fixed_8 | distinct | gate_up7 | decode-32 | 0.72 | b4_multi_copies | 29.2 | 21.0 |
| fixed_128 | uniform | q_o | decode-1 | 0.73 | b4_multi_copies | 11.5 | 8.4 |
| fixed_128 | uniform | down | decode-1 | 0.73 | b4_multi_copies | 14.0 | 10.3 |
| fixed_128 | distinct | q7_o | decode-1 | 0.73 | b4_multi_shared | 14.5 | 10.5 |
| fixed_128 | identical | q7_o | decode-1 | 0.73 | b4_multi_shared | 14.6 | 10.6 |
| fixed_128 | skewed | q_o | decode-1 | 0.74 | b4_multi_copies | 11.5 | 8.5 |
| fixed_128 | identical | q_o | decode-1 | 0.74 | b4_multi_shared | 11.4 | 8.5 |
| fixed_128 | uniform | q7_o | decode-1 | 0.74 | b4_multi_shared | 14.3 | 10.6 |
| fixed_128 | identical | gate_up7 | prefill-8192 | 0.75 | b3_multi | 1200.7 | 901.4 |
| fixed_128 | uniform | gate_up | decode-1 | 0.77 | b4_multi_copies | 12.3 | 9.5 |
| fixed_64 | skewed | k_v | decode-1 | 0.77 | b4_multi_shared | 9.8 | 7.6 |
| fixed_64 | identical | k_v | decode-1 | 0.77 | b4_multi_shared | 9.9 | 7.7 |
| fixed_128 | distinct | gate_up | decode-1 | 0.78 | b4_multi_copies | 12.2 | 9.6 |
| fixed_128 | identical | gate_up | decode-1 | 0.79 | b4_multi_copies | 12.1 | 9.6 |
| fixed_128 | uniform | kv7 | decode-8 | 0.79 | b4_multi_copies | 16.8 | 13.2 |
| mixed_8_16_32_64_128 | uniform | kv7 | decode-8 | 0.79 | b4_multi_copies | 13.9 | 11.0 |
| fixed_128 | uniform | gate_up7 | prefill-2048 | 0.79 | b3_multi | 303.1 | 240.9 |
| fixed_64 | uniform | q_o | decode-1 | 0.79 | b4_multi_shared | 9.9 | 7.8 |
| fixed_64 | uniform | k_v | decode-1 | 0.79 | b4_multi_shared | 9.8 | 7.7 |
| fixed_64 | identical | q7_o | decode-1 | 0.79 | b4_multi_shared | 11.6 | 9.2 |
| fixed_64 | uniform | kv7 | decode-1 | 0.79 | b4_multi_shared | 11.2 | 8.8 |
| fixed_128 | skewed | gate_up | decode-1 | 0.80 | b4_multi_copies | 12.1 | 9.6 |
| fixed_128 | identical | gate_up | decode-256 | 0.80 | b3_multi | 26.9 | 21.6 |
| fixed_8 | distinct | 4096x4096 | decode-128 | 0.80 | b4_multi_copies | 34.1 | 27.4 |
| fixed_64 | skewed | q_o | decode-1 | 0.80 | b4_multi_shared | 10.0 | 8.0 |
| fixed_64 | identical | down | decode-1 | 0.80 | b4_multi_copies | 11.6 | 9.2 |
| fixed_8 | distinct | q7_o | decode-128 | 0.80 | b4_multi_copies | 31.7 | 25.4 |
| fixed_64 | distinct | kv7 | decode-1 | 0.80 | b4_multi_shared | 10.9 | 8.7 |
| fixed_8 | distinct | down7 | decode-128 | 0.80 | b4_multi_copies | 67.6 | 53.8 |
| fixed_128 | skewed | kv7 | decode-8 | 0.81 | b4_multi_copies | 16.6 | 13.5 |
| fixed_64 | distinct | k_v | decode-1 | 0.81 | b4_multi_shared | 9.4 | 7.7 |
| fixed_64 | distinct | down | decode-1 | 0.81 | b4_multi_copies | 11.5 | 9.3 |
| fixed_64 | skewed | kv7 | decode-1 | 0.81 | b4_multi_shared | 11.0 | 8.9 |
| fixed_64 | identical | kv7 | decode-1 | 0.81 | b4_multi_copies | 11.0 | 8.9 |
| fixed_128 | distinct | q_o | decode-8 | 0.82 | b4_multi_copies | 14.6 | 12.0 |
| mixed_8_16_32_64_128 | distinct | down | decode-8 | 0.82 | b4_multi_copies | 16.5 | 13.5 |
| mixed_8_16_32_64_128 | distinct | kv7 | decode-8 | 0.82 | b4_multi_copies | 14.8 | 12.1 |
| fixed_128 | skewed | gate_up7 | decode-1 | 0.82 | b4_multi_copies | 18.1 | 14.9 |
| fixed_128 | identical | gate_up7 | decode-1 | 0.83 | b4_multi_shared | 18.0 | 15.0 |
| fixed_128 | skewed | gate_up7 | prefill-2048 | 0.83 | b3_multi | 303.8 | 251.4 |
| fixed_128 | distinct | down7 | decode-1 | 0.83 | b4_multi_copies | 19.8 | 16.3 |
| fixed_64 | uniform | 4096x4096 | decode-1 | 0.83 | b4_multi_shared | 11.5 | 9.5 |
| fixed_64 | skewed | 4096x4096 | decode-1 | 0.83 | b4_multi_copies | 11.3 | 9.4 |
| fixed_64 | distinct | q_o | decode-1 | 0.83 | b4_multi_shared | 9.7 | 8.1 |
| fixed_64 | identical | q_o | decode-1 | 0.83 | b4_multi_copies | 9.8 | 8.1 |
| fixed_64 | distinct | k_v | decode-8 | 0.83 | b4_multi_copies | 10.7 | 8.9 |
| fixed_64 | uniform | gate_up | decode-1 | 0.83 | b4_multi_copies | 10.3 | 8.5 |
| fixed_64 | skewed | gate_up | decode-1 | 0.83 | b4_multi_shared | 10.2 | 8.4 |
| fixed_64 | identical | gate_up | decode-1 | 0.83 | b4_multi_shared | 10.2 | 8.5 |
| fixed_64 | uniform | down | decode-1 | 0.83 | b4_multi_shared | 11.4 | 9.5 |
| fixed_64 | uniform | q7_o | decode-1 | 0.83 | b4_multi_copies | 11.3 | 9.3 |
| fixed_64 | skewed | q7_o | decode-1 | 0.83 | b4_multi_copies | 11.3 | 9.4 |
| fixed_128 | distinct | down | decode-8 | 0.84 | b4_multi_copies | 22.7 | 19.1 |
| fixed_128 | distinct | kv7 | decode-8 | 0.84 | b4_multi_copies | 19.4 | 16.4 |
| fixed_128 | distinct | gate_up7 | decode-1 | 0.84 | b4_multi_copies | 17.9 | 15.0 |
| fixed_8 | distinct | 4096x4096 | decode-32 | 0.84 | b4_multi_shared | 15.2 | 12.7 |
| fixed_64 | distinct | 4096x4096 | decode-1 | 0.84 | b4_multi_copies | 11.3 | 9.5 |
| fixed_64 | identical | 4096x4096 | decode-1 | 0.84 | b4_multi_shared | 11.3 | 9.5 |
| fixed_64 | skewed | down | decode-1 | 0.84 | b4_multi_copies | 11.4 | 9.5 |
| fixed_8 | distinct | q7_o | decode-32 | 0.84 | b4_multi_copies | 15.1 | 12.7 |
| fixed_64 | distinct | q7_o | decode-1 | 0.84 | b4_multi_copies | 11.2 | 9.4 |
| fixed_8 | distinct | down7 | decode-256 | 0.84 | b4_multi_copies | 106.4 | 89.2 |
| mixed_8_16_32_64 | distinct | q_o | decode-1 | 0.85 | b4_multi_copies | 8.9 | 7.6 |
| mixed_8_16_32_64_128 | uniform | q_o | decode-8 | 0.85 | b4_multi_copies | 11.4 | 9.7 |
| mixed_8_16_32_64_128 | skewed | q_o | decode-8 | 0.85 | b4_multi_copies | 11.0 | 9.4 |
| mixed_8_16_32_64_128 | uniform | down | decode-8 | 0.85 | b4_multi_copies | 14.2 | 12.1 |
| mixed_8_16_32_64 | uniform | kv7 | decode-1 | 0.85 | b4_multi_shared | 10.1 | 8.5 |
| fixed_128 | uniform | gate_up7 | decode-1 | 0.85 | b4_multi_copies | 17.9 | 15.2 |
| fixed_128 | uniform | down7 | decode-1 | 0.85 | b4_multi_shared | 19.4 | 16.6 |
| fixed_128 | skewed | down7 | decode-1 | 0.85 | b4_multi_shared | 19.6 | 16.6 |
| fixed_128 | identical | down7 | decode-1 | 0.85 | b4_multi_copies | 19.6 | 16.6 |
| fixed_8 | distinct | 4096x4096 | decode-8 | 0.85 | b4_multi_copies | 10.5 | 9.0 |
| fixed_64 | uniform | k_v | decode-8 | 0.85 | b4_multi_shared | 10.2 | 8.6 |
| fixed_64 | distinct | gate_up | decode-1 | 0.85 | b4_multi_copies | 10.3 | 8.8 |
| fixed_8 | distinct | gate_up7 | decode-8 | 0.85 | b4_multi_copies | 13.9 | 11.8 |
| fixed_128 | uniform | q_o | decode-8 | 0.86 | b4_multi_copies | 12.4 | 10.7 |
| mixed_8_16_32_64_128 | distinct | kv7 | decode-1 | 0.86 | b4_multi_copies | 10.3 | 8.9 |
| mixed_8_16_32_64_128 | uniform | kv7 | decode-1 | 0.86 | b4_multi_shared | 10.3 | 8.8 |
| mixed_8_16_32_64_128 | skewed | kv7 | decode-8 | 0.86 | b4_multi_copies | 12.8 | 11.0 |
| fixed_8 | uniform | q_o | decode-8 | 0.86 | b4_multi_copies | 8.5 | 7.3 |
| fixed_32 | skewed | q_o | decode-1 | 0.86 | b4_multi_copies | 9.1 | 7.8 |
| fixed_64 | skewed | q_o | decode-8 | 0.86 | b4_multi_copies | 10.7 | 9.2 |
| fixed_32 | identical | k_v | decode-1 | 0.86 | b4_multi_copies | 8.6 | 7.4 |
| fixed_8 | uniform | gate_up | decode-8 | 0.86 | b4_multi_copies | 8.9 | 7.6 |
| fixed_8 | distinct | gate_up7 | decode-256 | 0.86 | b4_multi_copies | 124.6 | 106.9 |
| fixed_8 | distinct | down7 | decode-32 | 0.86 | b4_multi_copies | 23.5 | 20.1 |
| fixed_128 | identical | 4096x4096 | decode-256 | 0.87 | b3_multi | 34.3 | 30.0 |
| fixed_128 | skewed | q_o | decode-8 | 0.87 | b4_multi_shared | 12.5 | 10.8 |
| mixed_8_16_32_64 | skewed | q_o | decode-1 | 0.87 | b4_multi_copies | 9.0 | 7.9 |
| mixed_8_16_32_64 | uniform | k_v | decode-1 | 0.87 | b4_multi_copies | 8.8 | 7.7 |
| mixed_8_16_32_64_128 | skewed | gate_up | decode-1 | 0.87 | b4_multi_copies | 9.8 | 8.6 |
| fixed_128 | uniform | down | decode-8 | 0.87 | b4_multi_copies | 17.0 | 14.9 |
| mixed_8_16_32_64_128 | identical | down | decode-1 | 0.87 | b4_multi_copies | 11.0 | 9.6 |
| mixed_8_16_32_64_128 | skewed | kv7 | decode-1 | 0.87 | b4_multi_copies | 10.2 | 8.9 |
| fixed_128 | uniform | gate_up7 | prefill-8192 | 0.87 | b3_multi | 1202.8 | 1049.0 |
| fixed_8 | distinct | q_o | decode-128 | 0.87 | b4_multi_shared | 14.8 | 12.9 |
| fixed_32 | distinct | q_o | decode-1 | 0.87 | b4_multi_shared | 9.0 | 7.8 |
| fixed_64 | distinct | q_o | decode-8 | 0.87 | b4_multi_copies | 11.3 | 9.9 |
| fixed_32 | uniform | k_v | decode-1 | 0.87 | b4_multi_shared | 8.7 | 7.5 |
| fixed_32 | skewed | k_v | decode-1 | 0.87 | b4_multi_copies | 8.8 | 7.6 |
| fixed_64 | distinct | down | decode-8 | 0.87 | b4_multi_copies | 15.6 | 13.5 |
| fixed_8 | distinct | kv7 | decode-32 | 0.87 | b4_multi_copies | 11.8 | 10.3 |
| fixed_64 | uniform | kv7 | decode-8 | 0.87 | b4_multi_copies | 12.4 | 10.7 |
| mixed_8_16_32_64_128 | identical | q_o | decode-1 | 0.88 | b4_multi_copies | 9.2 | 8.1 |
| mixed_8_16_32_64_128 | distinct | q_o | decode-8 | 0.88 | b4_multi_copies | 11.9 | 10.4 |
| mixed_8_16_32_64 | skewed | k_v | decode-1 | 0.88 | b4_multi_copies | 8.7 | 7.7 |
| mixed_8_16_32_64 | skewed | k_v | decode-8 | 0.88 | b4_multi_shared | 9.6 | 8.4 |
| mixed_8_16_32_64 | uniform | gate_up | decode-1 | 0.88 | b4_multi_copies | 9.3 | 8.2 |
| mixed_8_16_32_64_128 | distinct | down | decode-1 | 0.88 | b4_multi_copies | 10.9 | 9.5 |
| mixed_8_16_32_64 | identical | q7_o | decode-1 | 0.88 | b4_multi_copies | 10.3 | 9.1 |
| mixed_8_16_32_64_128 | identical | q7_o | decode-1 | 0.88 | b4_multi_copies | 10.5 | 9.3 |
| fixed_32 | uniform | q_o | decode-1 | 0.88 | b4_multi_copies | 8.9 | 7.8 |
| fixed_32 | skewed | q_o | decode-8 | 0.88 | b4_multi_copies | 9.6 | 8.5 |
| fixed_8 | uniform | k_v | decode-8 | 0.88 | b4_multi_copies | 8.3 | 7.3 |
| fixed_32 | distinct | k_v | decode-1 | 0.88 | b4_multi_shared | 8.7 | 7.7 |
| fixed_64 | skewed | k_v | decode-8 | 0.88 | b4_multi_shared | 9.8 | 8.7 |
| fixed_64 | identical | k_v | decode-8 | 0.88 | b4_multi_copies | 9.5 | 8.4 |
| fixed_32 | skewed | gate_up | decode-1 | 0.88 | b4_multi_copies | 9.1 | 8.0 |
| fixed_8 | distinct | down | decode-128 | 0.88 | b4_multi_shared | 23.4 | 20.7 |
| fixed_64 | distinct | kv7 | decode-8 | 0.88 | b4_multi_copies | 13.9 | 12.2 |
| fixed_64 | skewed | kv7 | decode-8 | 0.88 | b4_multi_copies | 12.5 | 11.0 |
| mixed_8_16_32_64 | uniform | q_o | decode-1 | 0.89 | b4_multi_copies | 8.7 | 7.7 |
| mixed_8_16_32_64 | uniform | q_o | decode-8 | 0.89 | b4_multi_copies | 9.9 | 8.9 |
| mixed_8_16_32_64_128 | distinct | q_o | decode-1 | 0.89 | b4_multi_copies | 9.2 | 8.1 |
| mixed_8_16_32_64_128 | uniform | q_o | decode-1 | 0.89 | b4_multi_copies | 9.3 | 8.3 |
| mixed_8_16_32_64 | distinct | k_v | decode-8 | 0.89 | b4_multi_copies | 9.6 | 8.6 |
| fixed_128 | skewed | down | decode-8 | 0.89 | b4_multi_shared | 17.2 | 15.4 |
| fixed_128 | identical | kv7 | decode-8 | 0.89 | b4_multi_shared | 14.2 | 12.7 |
| mixed_8_16_32_64_128 | identical | kv7 | decode-1 | 0.89 | b4_multi_copies | 10.1 | 9.0 |
| fixed_32 | identical | q_o | decode-1 | 0.89 | b4_multi_shared | 8.9 | 7.9 |
| fixed_64 | uniform | q_o | decode-8 | 0.89 | b4_multi_shared | 10.3 | 9.2 |
| fixed_8 | identical | k_v | decode-8 | 0.89 | b4_multi_shared | 7.9 | 7.1 |
| fixed_8 | uniform | k_v | decode-32 | 0.89 | b4_multi_shared | 8.5 | 7.6 |
| fixed_8 | distinct | gate_up | decode-8 | 0.89 | b4_multi_copies | 9.4 | 8.3 |
| fixed_8 | distinct | gate_up | decode-32 | 0.89 | b4_multi_copies | 13.7 | 12.2 |
| fixed_8 | uniform | down | decode-32 | 0.89 | b4_multi_shared | 10.7 | 9.6 |
| fixed_8 | distinct | q7_o | decode-8 | 0.89 | b4_multi_copies | 10.1 | 9.0 |
| fixed_32 | skewed | q7_o | decode-1 | 0.89 | b4_multi_copies | 10.0 | 8.9 |
| mixed_8_16_32_64_128 | identical | 4096x4096 | decode-1 | 0.90 | b4_multi_copies | 10.6 | 9.6 |
| mixed_8_16_32_64 | skewed | q_o | decode-8 | 0.90 | b4_multi_copies | 10.3 | 9.2 |
| mixed_8_16_32_64 | distinct | k_v | decode-1 | 0.90 | b4_multi_copies | 8.7 | 7.8 |
| mixed_8_16_32_64_128 | uniform | down | decode-1 | 0.90 | b4_multi_copies | 10.7 | 9.6 |
| mixed_8_16_32_64_128 | skewed | down | decode-1 | 0.90 | b4_multi_copies | 10.7 | 9.6 |
| mixed_8_16_32_64_128 | skewed | down | decode-8 | 0.90 | b4_multi_copies | 13.4 | 12.1 |
| fixed_128 | identical | q7_o | decode-256 | 0.90 | b3_multi | 30.4 | 27.3 |
| mixed_8_16_32_64 | distinct | kv7 | decode-8 | 0.90 | b4_multi_copies | 11.9 | 10.7 |
| mixed_8_16_32_64 | uniform | kv7 | decode-8 | 0.90 | b4_multi_copies | 10.9 | 9.9 |
| fixed_8 | skewed | q_o | decode-8 | 0.90 | b4_multi_shared | 8.5 | 7.6 |
| fixed_8 | uniform | q_o | decode-32 | 0.90 | b4_multi_shared | 8.8 | 7.9 |
| fixed_32 | uniform | q_o | decode-8 | 0.90 | b4_multi_shared | 9.6 | 8.6 |
| fixed_8 | identical | k_v | decode-1 | 0.90 | b4_multi_copies | 7.8 | 7.0 |
| fixed_32 | skewed | k_v | decode-8 | 0.90 | b4_multi_shared | 9.1 | 8.2 |
| fixed_32 | identical | k_v | decode-8 | 0.90 | b4_multi_copies | 8.9 | 8.0 |
| fixed_8 | uniform | gate_up | decode-1 | 0.90 | b4_multi_shared | 8.2 | 7.4 |
| fixed_8 | skewed | gate_up | decode-1 | 0.90 | b4_multi_shared | 8.2 | 7.4 |
| fixed_8 | skewed | gate_up | decode-8 | 0.90 | b4_multi_shared | 8.8 | 7.9 |
| fixed_8 | uniform | down | decode-8 | 0.90 | b4_multi_copies | 9.9 | 8.9 |
| fixed_8 | distinct | down | decode-32 | 0.90 | b4_multi_shared | 12.5 | 11.2 |
| fixed_32 | uniform | q7_o | decode-1 | 0.90 | b4_multi_shared | 9.9 | 8.9 |
| fixed_8 | uniform | kv7 | decode-8 | 0.90 | b4_multi_shared | 9.3 | 8.3 |
| fixed_64 | identical | gate_up7 | decode-1 | 0.90 | b4_multi_shared | 13.3 | 11.9 |
| fixed_64 | identical | gate_up7 | decode-256 | 0.90 | b3_multi | 42.2 | 38.1 |
| mixed_8_16_32_64 | distinct | 4096x4096 | decode-1 | 0.91 | b4_multi_copies | 10.1 | 9.2 |
| mixed_8_16_32_64_128 | uniform | 4096x4096 | decode-1 | 0.91 | b4_multi_copies | 10.6 | 9.6 |
| fixed_128 | identical | gate_up | prefill-8192 | 0.91 | b3_multi | 303.6 | 276.4 |
| mixed_8_16_32_64_128 | distinct | gate_up | decode-1 | 0.91 | b4_multi_copies | 9.7 | 8.8 |
| mixed_8_16_32_64_128 | uniform | gate_up | decode-1 | 0.91 | b4_multi_copies | 9.4 | 8.6 |
| mixed_8_16_32_64 | distinct | down | decode-8 | 0.91 | b4_multi_copies | 12.9 | 11.8 |
| mixed_8_16_32_64_128 | distinct | q7_o | decode-1 | 0.91 | b4_multi_copies | 10.2 | 9.3 |
| mixed_8_16_32_64 | distinct | kv7 | decode-1 | 0.91 | b4_multi_copies | 9.7 | 8.8 |
| fixed_8 | skewed | 4096x4096 | decode-8 | 0.91 | b4_multi_copies | 9.5 | 8.6 |
| fixed_8 | uniform | q_o | decode-1 | 0.91 | b4_multi_copies | 7.6 | 6.9 |
| fixed_32 | identical | q_o | decode-8 | 0.91 | b4_multi_shared | 9.1 | 8.3 |
| fixed_64 | identical | q_o | decode-8 | 0.91 | b4_multi_shared | 9.9 | 9.0 |
| fixed_8 | distinct | k_v | decode-32 | 0.91 | b4_multi_copies | 9.0 | 8.2 |
| fixed_8 | distinct | k_v | decode-128 | 0.91 | b4_multi_shared | 11.2 | 10.2 |
| fixed_32 | distinct | k_v | decode-32 | 0.91 | b4_multi_copies | 11.4 | 10.4 |
| fixed_8 | distinct | gate_up | decode-1 | 0.91 | b4_multi_copies | 8.2 | 7.4 |
| fixed_8 | identical | gate_up | decode-8 | 0.91 | b4_multi_shared | 8.3 | 7.6 |
| fixed_32 | uniform | gate_up | decode-1 | 0.91 | b4_multi_copies | 8.9 | 8.0 |
| fixed_32 | distinct | down | decode-1 | 0.91 | b4_multi_shared | 10.3 | 9.3 |
| fixed_32 | uniform | down | decode-1 | 0.91 | b4_multi_shared | 10.4 | 9.5 |
| fixed_32 | skewed | down | decode-1 | 0.91 | b4_multi_shared | 10.3 | 9.4 |
| fixed_32 | identical | down | decode-1 | 0.91 | b4_multi_copies | 10.3 | 9.3 |
| fixed_64 | skewed | down | decode-8 | 0.91 | b4_multi_copies | 12.9 | 11.8 |
| fixed_32 | identical | q7_o | decode-1 | 0.91 | b4_multi_shared | 10.0 | 9.1 |
| fixed_8 | skewed | kv7 | decode-8 | 0.91 | b4_multi_copies | 9.1 | 8.3 |
| fixed_8 | distinct | kv7 | decode-128 | 0.91 | b4_multi_copies | 19.1 | 17.4 |
| fixed_32 | skewed | kv7 | decode-1 | 0.91 | b4_multi_shared | 9.6 | 8.7 |
| fixed_64 | uniform | gate_up7 | decode-1 | 0.91 | b4_multi_copies | 13.2 | 12.0 |
| fixed_64 | skewed | gate_up7 | decode-1 | 0.91 | b4_multi_copies | 13.3 | 12.2 |
| mixed_8_16_32_64 | uniform | 4096x4096 | decode-1 | 0.92 | b4_multi_copies | 10.1 | 9.3 |
| mixed_8_16_32_64_128 | distinct | 4096x4096 | decode-1 | 0.92 | b4_multi_copies | 10.6 | 9.7 |
| mixed_8_16_32_64_128 | skewed | 4096x4096 | decode-1 | 0.92 | b4_multi_copies | 10.5 | 9.6 |
| fixed_128 | identical | q_o | decode-8 | 0.92 | b4_multi_copies | 11.4 | 10.5 |
| mixed_8_16_32_64 | identical | q_o | decode-1 | 0.92 | b4_multi_copies | 9.0 | 8.2 |
| mixed_8_16_32_64_128 | skewed | q_o | decode-1 | 0.92 | b4_multi_shared | 9.1 | 8.4 |
| mixed_8_16_32_64 | identical | gate_up | decode-1 | 0.92 | b4_multi_copies | 9.1 | 8.4 |
| fixed_128 | distinct | q7_o | decode-8 | 0.92 | b4_multi_copies | 25.4 | 23.5 |
| mixed_8_16_32_64 | skewed | kv7 | decode-1 | 0.92 | b4_multi_shared | 9.7 | 8.9 |
| fixed_8 | uniform | 4096x4096 | decode-8 | 0.92 | b4_multi_copies | 9.5 | 8.7 |
| fixed_32 | uniform | 4096x4096 | decode-1 | 0.92 | b4_multi_shared | 9.9 | 9.1 |
| fixed_32 | skewed | 4096x4096 | decode-1 | 0.92 | b4_multi_copies | 9.9 | 9.1 |
| fixed_8 | skewed | q_o | decode-1 | 0.92 | b4_multi_copies | 7.6 | 7.0 |
| fixed_8 | distinct | q_o | decode-8 | 0.92 | b4_multi_copies | 8.4 | 7.7 |
| fixed_8 | identical | q_o | decode-8 | 0.92 | b4_multi_copies | 8.0 | 7.3 |
| fixed_8 | distinct | q_o | decode-32 | 0.92 | b4_multi_copies | 9.6 | 8.8 |
| fixed_32 | distinct | q_o | decode-8 | 0.92 | b4_multi_copies | 9.7 | 8.9 |
| fixed_8 | uniform | k_v | decode-1 | 0.92 | b4_multi_copies | 7.6 | 7.0 |
| fixed_32 | uniform | k_v | decode-8 | 0.92 | b4_multi_copies | 8.9 | 8.1 |
| fixed_32 | identical | gate_up | decode-1 | 0.92 | b4_multi_shared | 8.9 | 8.2 |
| fixed_8 | skewed | down | decode-8 | 0.92 | b4_multi_copies | 9.7 | 8.9 |
| fixed_32 | distinct | down | decode-8 | 0.92 | b4_multi_shared | 12.2 | 11.3 |
| fixed_32 | uniform | down | decode-8 | 0.92 | b4_multi_shared | 11.2 | 10.2 |
| fixed_8 | distinct | kv7 | decode-8 | 0.92 | b4_multi_copies | 9.5 | 8.7 |
| fixed_32 | uniform | kv7 | decode-1 | 0.92 | b4_multi_copies | 9.4 | 8.7 |
| fixed_32 | identical | kv7 | decode-1 | 0.92 | b4_multi_copies | 9.5 | 8.8 |
| fixed_8 | distinct | gate_up7 | decode-1 | 0.92 | b4_multi_shared | 9.2 | 8.5 |
| fixed_8 | skewed | gate_up7 | decode-1 | 0.92 | b4_multi_copies | 9.3 | 8.6 |
| fixed_8 | identical | gate_up7 | decode-1 | 0.92 | b4_multi_shared | 9.2 | 8.4 |
| fixed_128 | distinct | 4096x4096 | decode-8 | 0.93 | b4_multi_copies | 27.7 | 25.6 |
| mixed_8_16_32_64 | identical | 4096x4096 | decode-1 | 0.93 | b4_multi_copies | 10.0 | 9.3 |
| mixed_8_16_32_64 | identical | k_v | decode-1 | 0.93 | b4_multi_copies | 8.6 | 8.0 |
| mixed_8_16_32_64 | uniform | k_v | decode-8 | 0.93 | b4_multi_copies | 9.3 | 8.6 |
| mixed_8_16_32_64 | skewed | gate_up | decode-1 | 0.93 | b4_multi_copies | 9.0 | 8.4 |
| mixed_8_16_32_64 | uniform | down | decode-1 | 0.93 | b4_multi_copies | 10.2 | 9.5 |
| mixed_8_16_32_64 | skewed | down | decode-1 | 0.93 | b4_multi_copies | 10.2 | 9.5 |
| mixed_8_16_32_64 | identical | down | decode-1 | 0.93 | b4_multi_copies | 10.2 | 9.5 |
| mixed_8_16_32_64 | uniform | down | decode-8 | 0.93 | b4_multi_copies | 11.7 | 10.8 |
| fixed_64 | distinct | 4096x4096 | decode-8 | 0.93 | b4_multi_copies | 17.8 | 16.5 |
| fixed_8 | skewed | q_o | decode-32 | 0.93 | b4_multi_copies | 8.8 | 8.2 |
| fixed_8 | skewed | k_v | decode-8 | 0.93 | b4_multi_shared | 7.8 | 7.3 |
| fixed_8 | identical | gate_up | decode-1 | 0.93 | b4_multi_shared | 8.1 | 7.5 |
| fixed_16 | skewed | gate_up | decode-1 | 0.93 | b4_multi_shared | 8.5 | 7.9 |
| fixed_8 | skewed | down | decode-1 | 0.93 | b4_multi_copies | 9.1 | 8.5 |
| fixed_8 | skewed | down | decode-32 | 0.93 | b4_multi_shared | 10.7 | 9.9 |
| fixed_8 | identical | q7_o | decode-1 | 0.93 | b4_multi_shared | 8.9 | 8.3 |
| fixed_64 | distinct | q7_o | decode-8 | 0.93 | b4_multi_copies | 16.9 | 15.7 |
| fixed_8 | uniform | kv7 | decode-32 | 0.93 | b4_multi_copies | 9.8 | 9.1 |
| fixed_32 | distinct | kv7 | decode-1 | 0.93 | b4_multi_copies | 9.6 | 8.9 |
| fixed_8 | uniform | gate_up7 | decode-8 | 0.93 | b4_multi_copies | 11.5 | 10.6 |
| fixed_64 | distinct | gate_up7 | decode-1 | 0.93 | b4_multi_copies | 13.0 | 12.1 |
| fixed_32 | identical | down7 | decode-8 | 0.93 | b3_multi | 14.2 | 13.3 |
| mixed_8_16_32_64 | skewed | 4096x4096 | decode-1 | 0.94 | b4_multi_copies | 9.9 | 9.3 |
| mixed_8_16_32_64 | distinct | q_o | decode-8 | 0.94 | b4_multi_copies | 10.0 | 9.4 |
| fixed_128 | distinct | gate_up | decode-8 | 0.94 | b4_multi_copies | 22.3 | 21.1 |
| fixed_128 | identical | gate_up | prefill-2048 | 0.94 | b3_multi | 82.9 | 78.2 |
| mixed_8_16_32_64 | distinct | gate_up | decode-1 | 0.94 | b4_multi_copies | 9.0 | 8.5 |
| mixed_8_16_32_64 | distinct | down | decode-1 | 0.94 | b4_multi_copies | 10.2 | 9.6 |
| mixed_8_16_32_64 | skewed | down | decode-8 | 0.94 | b4_multi_copies | 12.1 | 11.4 |
| mixed_8_16_32_64 | distinct | q7_o | decode-1 | 0.94 | b4_multi_copies | 9.7 | 9.1 |
| mixed_8_16_32_64 | uniform | q7_o | decode-1 | 0.94 | b4_multi_copies | 10.0 | 9.5 |
| mixed_8_16_32_64 | skewed | q7_o | decode-1 | 0.94 | b4_multi_copies | 9.9 | 9.4 |
| mixed_8_16_32_64_128 | uniform | q7_o | decode-1 | 0.94 | b4_multi_copies | 10.2 | 9.6 |
| mixed_8_16_32_64_128 | skewed | q7_o | decode-1 | 0.94 | b4_multi_copies | 10.2 | 9.6 |
| mixed_8_16_32_64 | skewed | kv7 | decode-8 | 0.94 | b4_multi_copies | 11.5 | 10.8 |
| mixed_8_16_32_64 | distinct | kv7 | decode-32 | 0.94 | b4_multi_copies | 17.4 | 16.4 |
| mixed_8_16_32_64_128 | distinct | kv7 | decode-32 | 0.94 | b4_multi_copies | 24.5 | 23.0 |
| fixed_8 | distinct | 4096x4096 | decode-1 | 0.94 | b4_multi_shared | 8.8 | 8.2 |
| fixed_8 | identical | 4096x4096 | decode-8 | 0.94 | b4_multi_shared | 8.9 | 8.4 |
| fixed_32 | identical | 4096x4096 | decode-1 | 0.94 | b4_multi_copies | 9.7 | 9.1 |
| fixed_8 | distinct | q_o | decode-1 | 0.94 | b4_multi_copies | 7.7 | 7.3 |
| fixed_8 | identical | q_o | decode-1 | 0.94 | b4_multi_copies | 8.0 | 7.5 |
| fixed_16 | distinct | q_o | decode-1 | 0.94 | b4_multi_copies | 8.2 | 7.7 |
| fixed_8 | distinct | k_v | decode-256 | 0.94 | b4_multi_copies | 14.1 | 13.3 |
| fixed_32 | uniform | k_v | decode-32 | 0.94 | b4_multi_copies | 9.7 | 9.1 |
| fixed_32 | distinct | gate_up | decode-1 | 0.94 | b4_multi_copies | 8.9 | 8.4 |
| fixed_8 | distinct | down | decode-8 | 0.94 | b4_multi_shared | 9.8 | 9.2 |
| fixed_64 | uniform | down | decode-8 | 0.94 | b4_multi_copies | 12.7 | 12.0 |
| fixed_8 | identical | q7_o | decode-8 | 0.94 | b4_multi_copies | 8.9 | 8.4 |
| fixed_32 | distinct | q7_o | decode-1 | 0.94 | b4_multi_shared | 9.9 | 9.2 |
| fixed_32 | distinct | kv7 | decode-8 | 0.94 | b4_multi_copies | 11.2 | 10.6 |
| fixed_16 | identical | down7 | decode-8 | 0.94 | b3_multi | 12.8 | 12.0 |
| mixed_8_16_32_64 | identical | k_v | decode-8 | 0.95 | b4_multi_copies | 8.8 | 8.4 |
| fixed_8 | skewed | 4096x4096 | decode-32 | 0.95 | b4_multi_copies | 11.5 | 10.9 |
| fixed_8 | distinct | q_o | decode-256 | 0.95 | b4_multi_copies | 18.6 | 17.6 |
| fixed_16 | skewed | q_o | decode-8 | 0.95 | b4_multi_copies | 8.7 | 8.2 |
| fixed_8 | skewed | k_v | decode-1 | 0.95 | b4_multi_shared | 7.6 | 7.2 |
| fixed_32 | distinct | k_v | decode-8 | 0.95 | b4_multi_copies | 9.0 | 8.5 |
| fixed_8 | distinct | gate_up | decode-256 | 0.95 | b4_multi_copies | 39.8 | 37.8 |
| fixed_8 | skewed | q7_o | decode-8 | 0.95 | b4_multi_copies | 9.3 | 8.8 |
| fixed_8 | uniform | kv7 | decode-1 | 0.95 | b4_multi_shared | 8.7 | 8.2 |
| fixed_8 | skewed | kv7 | decode-32 | 0.95 | b4_multi_copies | 9.9 | 9.4 |
| fixed_8 | uniform | gate_up7 | decode-1 | 0.95 | b4_multi_shared | 9.1 | 8.7 |
| fixed_64 | distinct | down7 | decode-1 | 0.95 | b4_multi_shared | 15.9 | 15.1 |

### S7. Unsupported (implementation, rank config, shape)

Rows the baseline cannot run (counted over distributions x token counts x seeds).

| impl | rank_cfg | shape | rows |
|---|---|---|---|
| b4_multi_copies | fixed_128 | k_v | 84 |
| b4_multi_copies | mixed_8_16_32_64_128 | k_v | 84 |
| b4_multi_shared | fixed_128 | k_v | 84 |
| b4_multi_shared | mixed_8_16_32_64_128 | k_v | 84 |
