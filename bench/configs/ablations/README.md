# Sweep configs not used by the final results

The configs left in `bench/configs/` are the ones behind the kept results:

| Configs | Results |
|---|---|
| `rf2_ideal_bound`, `rf2_ideal`, `rf2_skew` | `results/a100_2026-11-15` (final RF1/RF2 kernel sweeps) |
| `rf2_mixed*`, `multi_mixed_*` | `results/a100_2026-11-23_mixed` |
| `multi_a100_r*`, `multi_smoke` | `results/a100_2026-11-23_multi_v1` |
| `multi_main`, `multi_pages` | `results/h200_2026-11-03_multi` (the H200 side of multi_v1's H200-vs-A100 table) |
| `smoke` | Smoke runs in the job scripts |

The configs here belong to the October H200/A100 sweeps, the B2/B4 comparisons, the parity and
rank-path checks, the RF1 old-vs-new comparison and the early RF2 studies. Their results are in
`results/ablations/`.
