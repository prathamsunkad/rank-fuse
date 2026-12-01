### 06. RF2-multi variants vs RF1-MA

time(rf1_ma) / time(variant) over all shapes; > 1: the variant is faster. wins = batches where it is > 5% faster.

| r_max | variant | phase | speedup gmean (min-max) | wins >5% | best batch |
|---|---|---|---|---|---|
| 64 | rf2_ma_splitk | decode | 0.99x (0.55-1.28) | 326/4050 | 1.28x (gate_up7 decode-256 N=256 zipf skew_low seed 1) |
| 64 | rf2_ma_splitk | prefill | 1.03x (0.96-1.20) | 464/1620 | 1.20x (k_v prefill-8192 N=16 uniform skew_low seed 1) |
| 64 | rf2_ma_widths | decode | 0.99x (0.56-1.41) | 382/4050 | 1.41x (kv7 decode-256 N=4 zipf skew_low seed 1) |
| 64 | rf2_ma_widths | prefill | 1.03x (0.96-1.19) | 456/1620 | 1.19x (k_v prefill-8192 N=16 uniform uniform seed 1) |
| 64 | rf2_ma_bucketed | decode | 0.96x (0.56-1.27) | 400/4050 | 1.27x (gate_up7 decode-256 N=256 uniform skew_low seed 2) |
| 64 | rf2_ma_bucketed | prefill | 1.01x (0.88-1.23) | 351/1620 | 1.23x (k_v prefill-8192 N=1 uniform uniform seed 2) |
| 64 | rf1_ma_legacy | decode | 1.08x (0.60-1.32) | 2728/4050 | 1.32x (k_v decode-8 N=1 zipf all_max seed 2) |
| 64 | rf1_ma_legacy | prefill | 1.04x (0.99-1.16) | 428/1620 | 1.16x (k_v prefill-2048 N=1 zipf all_max seed 1) |
| 128 | rf2_ma_splitk | decode | 1.01x (0.61-1.79) | 806/4050 | 1.79x (gate_up7 decode-256 N=1 zipf uniform seed 2) |
| 128 | rf2_ma_splitk | prefill | 1.12x (0.91-1.53) | 978/1620 | 1.53x (gate_up7 prefill-8192 N=4 zipf skew_low seed 1) |
| 128 | rf2_ma_widths | decode | 1.01x (0.59-1.89) | 757/4050 | 1.89x (gate_up7 decode-256 N=1 zipf skew_low seed 0) |
| 128 | rf2_ma_widths | prefill | 1.12x (0.91-1.53) | 981/1620 | 1.53x (gate_up7 prefill-8192 N=4 zipf skew_low seed 1) |
| 128 | rf2_ma_bucketed | decode | 0.86x (0.42-2.04) | 254/4050 | 2.04x (gate_up7 decode-256 N=256 uniform skew_low seed 1) |
| 128 | rf2_ma_bucketed | prefill | 1.06x (0.56-1.73) | 590/1620 | 1.73x (down7 prefill-2048 N=1 uniform skew_low seed 2) |
| 128 | rf1_ma_legacy | decode | 1.06x (0.67-1.31) | 2209/4050 | 1.31x (gate_up decode-1 N=256 uniform skew_low seed 0) |
| 128 | rf1_ma_legacy | prefill | 0.96x (0.76-1.18) | 55/1620 | 1.18x (k_v prefill-2048 N=64 uniform skew_low seed 1) |
| 256 | rf2_ma_splitk | decode | 1.05x (0.57-2.53) | 1205/4050 | 2.53x (gate_up7 decode-256 N=1 zipf skew_low seed 1) |
| 256 | rf2_ma_splitk | prefill | 1.29x (0.96-2.01) | 1009/1620 | 2.01x (gate_up7 prefill-8192 N=4 uniform skew_low seed 1) |
| 256 | rf2_ma_widths | decode | 1.03x (0.57-2.48) | 1091/4050 | 2.48x (gate_up7 decode-256 N=1 zipf skew_low seed 1) |
| 256 | rf2_ma_widths | prefill | 1.29x (0.96-2.01) | 1009/1620 | 2.01x (gate_up7 prefill-8192 N=4 uniform skew_low seed 1) |
| 256 | rf2_ma_bucketed | decode | 1.07x (0.56-3.78) | 1321/4050 | 3.78x (gate_up7 decode-256 N=256 uniform skew_low seed 1) |
| 256 | rf2_ma_bucketed | prefill | 1.68x (0.85-5.05) | 962/1620 | 5.05x (gate_up7 prefill-8192 N=16 uniform skew_low seed 1) |
| 256 | rf1_ma_legacy | decode | 1.06x (0.65-1.30) | 2039/4050 | 1.30x (k_v decode-1 N=64 zipf skew_low seed 1) |
| 256 | rf1_ma_legacy | prefill | 0.99x (0.75-1.14) | 107/1620 | 1.14x (k_v prefill-2048 N=256 zipf skew_low seed 1) |
