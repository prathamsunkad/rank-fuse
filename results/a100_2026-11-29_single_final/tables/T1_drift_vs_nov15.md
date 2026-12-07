### T1. Time now / time on 15 Nov (same workloads, tuned table on)

Median over seeds per workload; gmean of new/old (< 1 = faster now). B1 is the drift control.

| impl | r_max | new/old gmean | range | workloads |
|---|---|---|---|---|
| rf1_fused | 64 | 0.998 | 0.99-1.01 | 84 |
| rf1_fused | 128 | 1.005 | 1.00-1.02 | 156 |
| rf1_fused | 256 | 1.007 | 0.99-1.03 | 156 |
| rf2_segment | 64 | 1.002 | 0.98-1.02 | 84 |
| rf2_segment | 128 | 1.003 | 0.98-1.02 | 156 |
| rf2_segment | 256 | 1.005 | 0.96-1.03 | 156 |
| rf2_index | 64 | 1.001 | 0.99-1.01 | 84 |
| rf2_index | 128 | 1.003 | 0.99-1.02 | 156 |
| rf2_index | 256 | 1.010 | 0.99-1.03 | 156 |
| rf2_ranges | 64 | 0.994 | 0.73-1.07 | 84 |
| rf2_ranges | 128 | 1.003 | 0.98-1.07 | 156 |
| rf2_ranges | 256 | 1.003 | 0.96-1.03 | 156 |
| rf2_ranges_seq | 64 | 0.999 | 0.99-1.02 | 84 |
| rf2_ranges_seq | 128 | 1.002 | 0.99-1.02 | 156 |
| rf2_ranges_seq | 256 | 1.004 | 0.99-1.02 | 156 |
| rf2_bucketed | 64 | 1.010 | 0.95-1.26 | 84 |
| rf2_bucketed | 128 | 1.001 | 0.97-1.05 | 156 |
| rf2_bucketed | 256 | 1.002 | 0.98-1.03 | 156 |
| rf2_bucketed_tuned | 64 | 1.008 | 0.91-1.28 | 84 |
| rf2_bucketed_tuned | 128 | 1.002 | 0.98-1.05 | 156 |
| rf2_bucketed_tuned | 256 | 1.003 | 0.96-1.03 | 156 |
| b1_padded | 64 | 1.002 | 1.00-1.01 | 84 |
| b1_padded | 128 | 1.001 | 0.99-1.01 | 156 |
| b1_padded | 256 | 1.004 | 1.00-1.02 | 156 |
