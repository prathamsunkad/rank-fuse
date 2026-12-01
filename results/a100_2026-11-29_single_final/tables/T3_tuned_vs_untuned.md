### T3. Tuned table on vs off (RANKFUSE_TUNED=0): time(off)/time(on)

> 1 means the tuned table helps. gmean [workloads where on is < 0.95x of off / workloads].

| impl | r_max | off/on |
|---|---|---|
| rf1_fused | 64 | 1.04 [0/84] |
| rf1_fused | 128 | 1.41 [0/156] |
| rf1_fused | 256 | 1.63 [0/156] |
| rf2_segment | 64 | 1.03 [5/84] |
| rf2_segment | 128 | 1.16 [6/156] |
| rf2_segment | 256 | 1.31 [0/156] |
| rf2_index | 64 | 1.03 [8/84] |
| rf2_index | 128 | 1.18 [7/156] |
| rf2_index | 256 | 1.31 [0/156] |
| rf2_ranges | 64 | 1.04 [0/84] |
| rf2_ranges | 128 | 1.24 [0/156] |
| rf2_ranges | 256 | 1.37 [1/156] |
| rf2_ranges_seq | 64 | 1.04 [0/84] |
| rf2_ranges_seq | 128 | 1.23 [0/156] |
| rf2_ranges_seq | 256 | 1.35 [0/156] |
| rf2_bucketed | 64 | 0.96 [16/84] |
| rf2_bucketed | 128 | 1.00 [52/156] |
| rf2_bucketed | 256 | 1.12 [12/156] |
| rf2_bucketed_tuned | 64 | 1.01 [3/84] |
| rf2_bucketed_tuned | 128 | 1.03 [62/156] |
| rf2_bucketed_tuned | 256 | 0.96 [83/156] |
| b1_padded | 64 | 1.00 [0/84] |
| b1_padded | 128 | 1.00 [0/156] |
| b1_padded | 256 | 1.00 [0/156] |
