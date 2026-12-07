### 12. Seed-to-seed spread

Per seed: geometric-mean speedup of RF1-MA over every batch of that seed. Last column: max / min RF1-MA time over the 3 seeds of the same batch (seeds change weights, adapter draws and ranks).

| r_max | baseline | speedup per seed (0 / 1 / 2) | rf1_ma time max/min over seeds |
|---|---|---|---|
| 64 | b3_multi | 2.281x / 2.303x / 2.291x | 1.074x (max 2.04x) |
| 64 | b4_multi_copies | 3.297x / 3.214x / 3.275x | 1.074x (max 2.04x) |
| 128 | b3_multi | 2.590x / 2.585x / 2.575x | 1.125x (max 2.14x) |
| 128 | b4_multi_copies | 3.998x / 3.851x / 3.903x | 1.125x (max 2.14x) |
| 256 | b3_multi | 2.554x / 2.474x / 2.424x | 1.275x (max 5.96x) |
| 256 | b4_multi_copies | 3.948x / 3.704x / 3.694x | 1.275x (max 5.96x) |
