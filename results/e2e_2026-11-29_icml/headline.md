
### q05 part B: uniform_s0, uniform_s1, uniform_s2

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 60 | TTFT p50 ms @ 60 |
|---|---|---|---|---|---|---|---|---|---|
| base | 112.2 ± 2.0 | 115.6 ± 2.5 | 120.0 ± 0.0 | 115.6 ± 2.5 | 120.0 ± 0.0 | 115.6 ± 2.5 | 120.0 ± 0.0 | 2.3 ± 0.0 | 15.8 ± 0.4 |
| rankfuse-skip | 99.2 ± 3.5 | 100.9 ± 3.6 | 106.7 ± 5.8 | 100.9 ± 3.6 | 106.7 ± 5.8 | 102.5 ± 1.6 | 113.3 ± 5.8 | 3.8 ± 0.3 | 27.2 ± 2.4 |
| rankfuse | 99.0 ± 2.0 | 100.0 ± 4.1 | 106.7 ± 5.8 | 100.0 ± 4.1 | 106.7 ± 5.8 | 100.1 ± 4.0 | 113.3 ± 5.8 | 3.7 ± 0.1 | 26.8 ± 0.6 |
| stock-full | 73.6 ± 2.7 | 78.7 ± 3.6 | 86.7 ± 5.8 | 78.7 ± 3.6 | 86.7 ± 5.8 | 78.8 ± 3.7 | 86.7 ± 5.8 | 10.9 ± 0.2 | 59.8 ± 4.3 |
| stock-pad | 66.1 ± 1.6 | 65.7 ± 3.6 | 76.7 ± 5.8 | 65.7 ± 3.6 | 76.7 ± 5.8 | 66.0 ± 4.0 | 80.0 ± 10.0 | 12.6 ± 0.2 | 74.0 ± 6.5 |

### q05 part A: skewed

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 60 | TTFT p50 ms @ 60 |
|---|---|---|---|---|---|---|---|---|---|
| rankfuse-skip | 99.5 | 101.7 | 110.0 | 101.7 | 110.0 | 104.5 | 120.0 | 3.7 | 26.4 |
| rankfuse | 98.3 | 101.4 | 110.0 | 101.4 | 110.0 | 101.4 | 110.0 | 3.8 | 27.8 |
| stock-pad | 66.6 | 67.2 | 80.0 | 67.2 | 80.0 | 67.2 | 80.0 | 12.9 | 74.2 |

### q05 part A: fixed8

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 60 | TTFT p50 ms @ 60 |
|---|---|---|---|---|---|---|---|---|---|
| rankfuse-skip | 102.9 | 102.6 | 110.0 | 102.6 | 110.0 | 102.6 | 120.0 | 3.3 | 25.8 |
| rankfuse | 99.9 | 101.7 | 110.0 | 101.7 | 110.0 | 103.0 | 120.0 | 3.7 | 26.7 |
| stock-r8 | 77.7 | 91.8 | 100.0 | 91.8 | 100.0 | 92.3 | 100.0 | 4.6 | 43.9 |

### q05 part A: fixed64

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 60 | TTFT p50 ms @ 60 |
|---|---|---|---|---|---|---|---|---|---|
| rankfuse-skip | 102.1 | 102.4 | 110.0 | 102.4 | 110.0 | 102.4 | 120.0 | 3.2 | 26.1 |
| rankfuse | 100.7 | 106.6 | 120.0 | 106.6 | 120.0 | 107.5 | 120.0 | 3.7 | 26.6 |
| stock-r64 | 74.8 | 89.6 | 100.0 | 89.6 | 100.0 | 90.7 | 100.0 | 5.4 | 45.2 |

### q05 part A: uniform_s0

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 60 | TTFT p50 ms @ 60 |
|---|---|---|---|---|---|---|---|---|---|
| base | 108.8 | 112.9 | 120.0 | 112.9 | 120.0 | 112.9 | 120.0 | 2.3 | 16.1 |

### q7 part B: uniform_s0, uniform_s1, uniform_s2

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 20 | TTFT p50 ms @ 20 |
|---|---|---|---|---|---|---|---|---|---|
| base | 55.9 ± 1.6 | 48.2 ± 0.9 | 52.0 ± 0.0 | 48.3 ± 1.0 | 52.0 ± 0.0 | 48.5 ± 1.1 | 52.0 ± 0.0 | 7.1 ± 0.1 | 24.5 ± 0.6 |
| rankfuse-skip | 39.0 ± 0.5 | 30.0 ± 0.8 | 34.7 ± 2.3 | 34.5 ± 4.3 | 40.0 ± 4.0 | 36.8 ± 3.1 | 42.7 ± 2.3 | 11.4 ± 0.3 | 39.8 ± 1.8 |
| rankfuse | 34.4 ± 0.2 | 24.4 ± 0.9 | 26.7 ± 2.3 | 31.0 ± 1.0 | 34.7 ± 2.3 | 32.7 ± 1.3 | 37.3 ± 2.3 | 12.1 ± 0.6 | 45.5 ± 3.5 |
| stock-full | 31.7 ± 0.8 | 18.0 ± 0.5 | 20.0 ± 0.0 | 27.4 ± 1.3 | 30.7 ± 6.1 | 29.1 ± 1.8 | 33.3 ± 2.3 | 17.6 ± 1.7 | 62.1 ± 6.1 |
| stock-pad | 27.5 ± 0.7 | 2.3 ± 0.5 | 0.0 ± 0.0 | 20.7 ± 1.1 | 26.7 ± 2.3 | 24.1 ± 0.8 | 30.7 ± 2.3 | 31.9 ± 0.7 | 101.3 ± 10.4 |

### q7 part A: skewed

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 20 | TTFT p50 ms @ 20 |
|---|---|---|---|---|---|---|---|---|---|
| rankfuse-skip | 41.1 | 31.5 | 36.0 | 38.7 | 44.0 | 38.7 | 44.0 | 9.9 | 34.7 |
| rankfuse | 34.1 | 24.8 | 28.0 | 30.9 | 36.0 | 31.1 | 36.0 | 11.3 | 41.3 |
| stock-pad | 26.5 | 6.9 | 0.0 | 20.9 | 28.0 | 22.2 | 28.0 | 33.1 | 99.6 |

### q7 part A: fixed8

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 20 | TTFT p50 ms @ 20 |
|---|---|---|---|---|---|---|---|---|---|
| rankfuse-skip | 45.7 | 40.4 | 48.0 | 41.9 | 48.0 | 42.6 | 48.0 | 8.5 | 30.6 |
| rankfuse | 43.7 | 34.7 | 40.0 | 40.7 | 48.0 | 41.5 | 48.0 | 11.1 | 40.9 |
| stock-r8 | 40.5 | 31.4 | 36.0 | 38.6 | 44.0 | 38.6 | 44.0 | 10.1 | 39.0 |

### q7 part A: fixed64

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 20 | TTFT p50 ms @ 20 |
|---|---|---|---|---|---|---|---|---|---|
| rankfuse-skip | 46.1 | 38.5 | 44.0 | 42.6 | 48.0 | 45.4 | 52.0 | 8.9 | 33.1 |
| rankfuse | 43.3 | 33.6 | 40.0 | 41.7 | 48.0 | 41.7 | 48.0 | 11.0 | 39.9 |
| stock-r64 | 39.5 | 28.7 | 36.0 | 35.3 | 40.0 | 38.1 | 44.0 | 10.8 | 40.7 |

### q7 part A: uniform_s0

| system | max req/s (rate inf) | max goodput ttft0.5_tpot0.025 | cap@90% ttft0.5_tpot0.025 | max goodput ttft0.5_tpot0.05 | cap@90% ttft0.5_tpot0.05 | max goodput ttft1_tpot0.1 | cap@90% ttft1_tpot0.1 | TPOT p50 ms @ 20 | TTFT p50 ms @ 20 |
|---|---|---|---|---|---|---|---|---|---|
| base | 54.6 | 47.2 | 52.0 | 47.3 | 52.0 | 47.3 | 52.0 | 7.0 | 24.8 |
