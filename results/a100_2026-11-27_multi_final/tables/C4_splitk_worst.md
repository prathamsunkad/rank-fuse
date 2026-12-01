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
