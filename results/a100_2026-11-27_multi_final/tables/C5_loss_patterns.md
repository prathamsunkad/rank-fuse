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
