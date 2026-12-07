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
