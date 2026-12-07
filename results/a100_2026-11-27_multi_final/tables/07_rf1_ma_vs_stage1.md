### 07. RF1-MA (shuffled page pool) vs Stage 1 rf1_fused at one adapter

time(rf1_ma) / time(stage1_rf1_fused) on the same batch (1.00x = no cost of the multi-adapter machinery and page table).

| r_max | phase | time ratio gmean (min-max) | batches |
|---|---|---|---|
| 64 | decode | - | 0 |
| 64 | prefill | - | 0 |
| 128 | decode | - | 0 |
| 128 | prefill | - | 0 |
| 256 | decode | - | 0 |
| 256 | prefill | - | 0 |
