### T8. Per-batch preparation cost on the host (wall us)

prepare:<impl> = the impl's prepare() call; sort/rangeplan = host-side scheduling the sorted path needs.

| r_max | item | phase | median us | max us | batches |
|---|---|---|---|---|---|
| 128 | prepare:b1_padded | decode | 35.9 | 37.0 | 960 |
| 128 | prepare:b1_padded | prefill | 36.5 | 37.2 | 384 |
| 128 | prepare:b3_vllm | decode | 527.6 | 537.6 | 960 |
| 128 | prepare:b3_vllm | prefill | 586.6 | 655.8 | 384 |
| 128 | prepare:b4_slora_copies | decode | 134.6 | 137.8 | 960 |
| 128 | prepare:b4_slora_copies | prefill | 162.7 | 193.5 | 384 |
| 128 | prepare:b4_slora_shared | decode | 133.4 | 136.8 | 960 |
| 128 | prepare:b4_slora_shared | prefill | 161.5 | 193.6 | 384 |
| 128 | prepare:rf1_fused | decode | 36.4 | 37.4 | 960 |
| 128 | prepare:rf1_fused | prefill | 35.7 | 36.7 | 384 |
| 128 | prepare:rf2_bucketed_tuned | decode | 241.5 | 333.0 | 960 |
| 128 | prepare:rf2_bucketed_tuned | prefill | 434.8 | 661.7 | 384 |
| 128 | prepare:rf2_index | decode | 106.8 | 109.5 | 960 |
| 128 | prepare:rf2_index | prefill | 109.7 | 123.4 | 384 |
| 128 | prepare:rf2_ranges | decode | 141.2 | 479.8 | 960 |
| 128 | prepare:rf2_ranges | prefill | 191.8 | 272.2 | 384 |
| 128 | prepare:rf2_segment | decode | 36.1 | 37.4 | 960 |
| 128 | prepare:rf2_segment | prefill | 36.3 | 37.3 | 384 |
| 128 | rangeplan_host | decode | 110.9 | 449.8 | 960 |
| 128 | rangeplan_host | prefill | 159.4 | 236.9 | 384 |
| 128 | sort_requests_host | decode | 7.1 | 20.4 | 960 |
| 128 | sort_requests_host | prefill | 6.7 | 8.9 | 384 |
| 128 | sorted_path_host | decode | 117.3 | 468.6 | 960 |
| 128 | sorted_path_host | prefill | 166.0 | 244.2 | 384 |
| 64 | prepare:b1_padded | decode | 36.1 | 37.8 | 960 |
| 64 | prepare:b1_padded | prefill | 36.5 | 37.4 | 384 |
| 64 | prepare:b3_vllm | decode | 534.1 | 543.7 | 960 |
| 64 | prepare:b3_vllm | prefill | 591.5 | 657.0 | 384 |
| 64 | prepare:b4_slora_copies | decode | 135.3 | 141.2 | 960 |
| 64 | prepare:b4_slora_copies | prefill | 162.5 | 192.9 | 384 |
| 64 | prepare:b4_slora_shared | decode | 134.0 | 138.6 | 960 |
| 64 | prepare:b4_slora_shared | prefill | 161.4 | 193.6 | 384 |
| 64 | prepare:rf1_fused | decode | 36.4 | 37.5 | 960 |
| 64 | prepare:rf1_fused | prefill | 35.7 | 37.1 | 384 |
| 64 | prepare:rf2_bucketed_tuned | decode | 245.3 | 304.3 | 960 |
| 64 | prepare:rf2_bucketed_tuned | prefill | 430.8 | 618.3 | 384 |
| 64 | prepare:rf2_index | decode | 107.4 | 109.5 | 960 |
| 64 | prepare:rf2_index | prefill | 109.8 | 122.6 | 384 |
| 64 | prepare:rf2_ranges | decode | 142.9 | 412.0 | 960 |
| 64 | prepare:rf2_ranges | prefill | 193.8 | 260.2 | 384 |
| 64 | prepare:rf2_segment | decode | 36.2 | 37.4 | 960 |
| 64 | prepare:rf2_segment | prefill | 36.4 | 37.4 | 384 |
| 64 | rangeplan_host | decode | 112.6 | 381.8 | 960 |
| 64 | rangeplan_host | prefill | 160.2 | 223.9 | 384 |
| 64 | sort_requests_host | decode | 7.0 | 19.5 | 960 |
| 64 | sort_requests_host | prefill | 6.6 | 9.0 | 384 |
| 64 | sorted_path_host | decode | 118.8 | 400.1 | 960 |
| 64 | sorted_path_host | prefill | 167.2 | 231.1 | 384 |
