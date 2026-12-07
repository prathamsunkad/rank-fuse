### S5. Fastest implementation per batch

Number of batches (9 shapes x 4 distributions x 3 seeds) each implementation is fastest on; last column: which baseline is the best baseline and how often.

| rank_cfg | tokens | batches | rf1_ma | rf2_ma_splitk | b1_multi | b3_multi | b4_multi_copies | b4_multi_shared | best baseline |
|---|---|---|---|---|---|---|---|---|---|
| fixed_8 | decode-1 | 108 | 22 | 11 | 0 | 1 | 39 | 35 | b4_multi_copies:54, b4_multi_shared:53, b3_multi:1 |
| fixed_8 | decode-8 | 108 | 10 | 6 | 0 | 0 | 52 | 40 | b4_multi_copies:61, b4_multi_shared:47 |
| fixed_8 | decode-32 | 108 | 27 | 19 | 0 | 0 | 42 | 20 | b4_multi_copies:70, b4_multi_shared:34, b3_multi:4 |
| fixed_8 | decode-128 | 108 | 43 | 35 | 0 | 0 | 17 | 13 | b4_multi_copies:72, b4_multi_shared:33, b3_multi:3 |
| fixed_8 | decode-256 | 108 | 46 | 38 | 0 | 0 | 23 | 1 | b4_multi_copies:77, b4_multi_shared:21, b3_multi:10 |
| fixed_8 | prefill-2048 | 108 | 63 | 45 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_8 | prefill-8192 | 108 | 60 | 48 | 0 | 0 | 0 | 0 | b3_multi:105, b4_multi_copies:3 |
| fixed_16 | decode-1 | 108 | 40 | 33 | 0 | 1 | 16 | 18 | b4_multi_shared:54, b4_multi_copies:42, b3_multi:12 |
| fixed_16 | decode-8 | 108 | 34 | 35 | 0 | 4 | 20 | 15 | b4_multi_copies:50, b4_multi_shared:46, b3_multi:12 |
| fixed_16 | decode-32 | 108 | 67 | 32 | 0 | 0 | 9 | 0 | b4_multi_copies:62, b4_multi_shared:27, b3_multi:19 |
| fixed_16 | decode-128 | 108 | 52 | 50 | 0 | 0 | 5 | 1 | b4_multi_copies:56, b3_multi:32, b4_multi_shared:17, b1_multi:3 |
| fixed_16 | decode-256 | 108 | 55 | 53 | 0 | 0 | 0 | 0 | b3_multi:53, b4_multi_copies:46, b4_multi_shared:6, b1_multi:3 |
| fixed_16 | prefill-2048 | 108 | 62 | 46 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_16 | prefill-8192 | 108 | 62 | 46 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_32 | decode-1 | 108 | 27 | 3 | 0 | 0 | 40 | 38 | b4_multi_copies:56, b4_multi_shared:46, b3_multi:6 |
| fixed_32 | decode-8 | 108 | 51 | 9 | 0 | 3 | 22 | 23 | b4_multi_copies:62, b4_multi_shared:38, b3_multi:8 |
| fixed_32 | decode-32 | 108 | 75 | 23 | 0 | 0 | 8 | 2 | b4_multi_copies:56, b3_multi:34, b4_multi_shared:18 |
| fixed_32 | decode-128 | 108 | 94 | 14 | 0 | 0 | 0 | 0 | b3_multi:71, b4_multi_copies:31, b4_multi_shared:3, b1_multi:3 |
| fixed_32 | decode-256 | 108 | 85 | 23 | 0 | 0 | 0 | 0 | b3_multi:78, b4_multi_copies:22, b4_multi_shared:5, b1_multi:3 |
| fixed_32 | prefill-2048 | 108 | 49 | 59 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_32 | prefill-8192 | 108 | 67 | 41 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_64 | decode-1 | 108 | 12 | 0 | 0 | 0 | 42 | 54 | b4_multi_shared:58, b4_multi_copies:50 |
| fixed_64 | decode-8 | 108 | 56 | 2 | 0 | 1 | 36 | 13 | b4_multi_copies:61, b4_multi_shared:38, b3_multi:9 |
| fixed_64 | decode-32 | 108 | 87 | 14 | 0 | 0 | 4 | 3 | b4_multi_copies:53, b3_multi:40, b4_multi_shared:15 |
| fixed_64 | decode-128 | 108 | 86 | 22 | 0 | 0 | 0 | 0 | b3_multi:78, b4_multi_copies:26, b1_multi:3, b4_multi_shared:1 |
| fixed_64 | decode-256 | 108 | 78 | 27 | 0 | 3 | 0 | 0 | b3_multi:78, b4_multi_copies:24, b4_multi_shared:3, b1_multi:3 |
| fixed_64 | prefill-2048 | 108 | 55 | 53 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_64 | prefill-8192 | 108 | 90 | 18 | 0 | 0 | 0 | 0 | b3_multi:108 |
| fixed_128 | decode-1 | 108 | 15 | 0 | 0 | 0 | 52 | 41 | b4_multi_copies:52, b4_multi_shared:44, b3_multi:12 |
| fixed_128 | decode-8 | 108 | 46 | 13 | 0 | 0 | 36 | 13 | b4_multi_copies:61, b3_multi:25, b4_multi_shared:22 |
| fixed_128 | decode-32 | 108 | 72 | 28 | 0 | 2 | 6 | 0 | b3_multi:59, b4_multi_copies:43, b4_multi_shared:5, b1_multi:1 |
| fixed_128 | decode-128 | 108 | 78 | 28 | 0 | 2 | 0 | 0 | b3_multi:81, b4_multi_copies:24, b1_multi:3 |
| fixed_128 | decode-256 | 108 | 75 | 19 | 0 | 14 | 0 | 0 | b3_multi:81, b4_multi_copies:24, b1_multi:3 |
| fixed_128 | prefill-2048 | 108 | 91 | 6 | 0 | 11 | 0 | 0 | b3_multi:108 |
| fixed_128 | prefill-8192 | 108 | 100 | 0 | 0 | 8 | 0 | 0 | b3_multi:105, b1_multi:3 |
| mixed_8_16_32_64 | decode-1 | 108 | 37 | 9 | 0 | 0 | 46 | 16 | b4_multi_copies:83, b4_multi_shared:25 |
| mixed_8_16_32_64 | decode-8 | 108 | 53 | 20 | 0 | 0 | 27 | 8 | b4_multi_copies:84, b4_multi_shared:18, b3_multi:6 |
| mixed_8_16_32_64 | decode-32 | 108 | 69 | 33 | 0 | 0 | 5 | 1 | b4_multi_copies:72, b3_multi:29, b4_multi_shared:7 |
| mixed_8_16_32_64 | decode-128 | 108 | 57 | 51 | 0 | 0 | 0 | 0 | b3_multi:65, b4_multi_copies:40, b1_multi:3 |
| mixed_8_16_32_64 | decode-256 | 108 | 23 | 84 | 0 | 1 | 0 | 0 | b3_multi:70, b4_multi_copies:35, b1_multi:3 |
| mixed_8_16_32_64 | prefill-2048 | 108 | 27 | 81 | 0 | 0 | 0 | 0 | b3_multi:108 |
| mixed_8_16_32_64 | prefill-8192 | 108 | 27 | 81 | 0 | 0 | 0 | 0 | b3_multi:108 |
| mixed_8_16_32_64_128 | decode-1 | 108 | 52 | 12 | 0 | 0 | 34 | 10 | b4_multi_copies:81, b4_multi_shared:15, b3_multi:12 |
| mixed_8_16_32_64_128 | decode-8 | 108 | 42 | 37 | 0 | 0 | 26 | 3 | b4_multi_copies:86, b3_multi:16, b4_multi_shared:6 |
| mixed_8_16_32_64_128 | decode-32 | 108 | 42 | 63 | 0 | 0 | 3 | 0 | b4_multi_copies:64, b3_multi:43, b1_multi:1 |
| mixed_8_16_32_64_128 | decode-128 | 108 | 26 | 82 | 0 | 0 | 0 | 0 | b3_multi:71, b4_multi_copies:33, b1_multi:4 |
| mixed_8_16_32_64_128 | decode-256 | 108 | 17 | 90 | 0 | 1 | 0 | 0 | b3_multi:76, b4_multi_copies:29, b1_multi:3 |
| mixed_8_16_32_64_128 | prefill-2048 | 108 | 26 | 82 | 0 | 0 | 0 | 0 | b3_multi:102, b1_multi:6 |
| mixed_8_16_32_64_128 | prefill-8192 | 108 | 20 | 88 | 0 | 0 | 0 | 0 | b3_multi:99, b1_multi:9 |
