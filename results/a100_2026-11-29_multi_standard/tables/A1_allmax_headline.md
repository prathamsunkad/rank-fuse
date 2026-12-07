### A1. Fixed rank per adapter (all_max slice of the final sweep): speedup vs baselines

Every request at r_max, so each adapter runs at one fixed rank = r_max. time(baseline) / time(impl), gmean (min-max) over 9 shapes x 5 adapter counts x 2 popularities x 7 token counts x 3 seeds; slower = speedup < 0.95x.

| r_max | phase | baseline | rf1_ma | slower | rf2_ma_splitk | slower |
|---|---|---|---|---|---|---|
| 64 | decode | b3_multi | 1.54x (0.88-3.82) | 8/1350 | 1.50x (0.87-3.81) | 10/1350 |
| 64 | decode | b4_multi_copies | 1.66x (0.79-11.66) | 297/1350 | 1.62x (0.75-11.66) | 369/1350 |
| 64 | decode | b4_multi_shared | 1.68x (0.77-11.74) | 279/1350 | 1.64x (0.77-11.72) | 352/1350 |
| 64 | decode | b1_multi | 7.29x (1.60-119.79) | 0/1350 | 7.10x (1.55-120.67) | 0/1350 |
| 64 | prefill | b3_multi | 1.89x (1.20-6.22) | 0/540 | 1.88x (1.21-6.18) | 0/540 |
| 64 | prefill | b4_multi_copies | 21.64x (10.90-31.75) | 0/540 | 21.54x (10.90-31.36) | 0/540 |
| 64 | prefill | b4_multi_shared | 21.76x (11.13-31.73) | 0/540 | 21.66x (11.01-31.32) | 0/540 |
| 64 | prefill | b1_multi | 6.46x (2.14-20.16) | 0/540 | 6.43x (2.13-20.28) | 0/540 |
| 128 | decode | b3_multi | 1.49x (0.54-4.23) | 31/1350 | 1.46x (0.49-4.26) | 42/1350 |
| 128 | decode | b4_multi_copies | 1.87x (0.64-14.27) | 351/1200 | 1.84x (0.62-13.67) | 358/1200 |
| 128 | decode | b4_multi_shared | 1.89x (0.64-14.11) | 341/1200 | 1.86x (0.62-13.58) | 349/1200 |
| 128 | decode | b1_multi | 5.39x (1.31-73.58) | 0/1350 | 5.28x (1.28-73.48) | 0/1350 |
| 128 | prefill | b3_multi | 1.90x (0.77-10.27) | 27/540 | 1.82x (0.72-10.17) | 41/540 |
| 128 | prefill | b4_multi_copies | 27.80x (20.60-40.00) | 0/480 | 26.57x (19.10-39.11) | 0/480 |
| 128 | prefill | b4_multi_shared | 27.87x (20.95-40.06) | 0/480 | 26.63x (19.41-39.29) | 0/480 |
| 128 | prefill | b1_multi | 4.26x (1.64-20.14) | 0/540 | 4.08x (1.63-19.10) | 0/540 |
| 256 | decode | b3_multi | 1.33x (0.27-5.53) | 181/1350 | 1.31x (0.27-5.49) | 189/1350 |
| 256 | decode | b4_multi_copies | 1.92x (0.49-14.22) | 351/1200 | 1.89x (0.47-14.26) | 355/1200 |
| 256 | decode | b4_multi_shared | 1.94x (0.48-14.36) | 349/1200 | 1.91x (0.47-14.39) | 351/1200 |
| 256 | decode | b1_multi | 3.42x (0.67-49.68) | 85/1350 | 3.37x (0.66-49.20) | 86/1350 |
| 256 | prefill | b3_multi | 1.28x (0.39-9.58) | 176/540 | 1.27x (0.38-9.47) | 176/540 |
| 256 | prefill | b4_multi_copies | 21.10x (15.16-27.94) | 0/480 | 20.95x (14.93-27.80) | 0/480 |
| 256 | prefill | b4_multi_shared | 21.14x (15.21-27.93) | 0/480 | 20.99x (14.98-27.83) | 0/480 |
| 256 | prefill | b1_multi | 1.71x (0.71-13.84) | 45/540 | 1.70x (0.71-13.74) | 47/540 |
