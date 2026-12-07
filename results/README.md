# RankFuse results

Start here. This folder holds the latest run of each experiment, plus two earlier runs that those
runs still cite. Superseded and ablation-only runs are in [ablations/](ablations/README.md).

| Folder / file | Experiment | Status |
|---|---|---|
| [a100_2026-11-15/](a100_2026-11-15/SUMMARY.md) | Single-adapter kernels: RF1 / RF2 (`rf2_ranges`) vs B1, by r_max | **Final** |
| [a100_2026-11-23_mixed/](a100_2026-11-23_mixed/README.md) | Mixed batching (chunked prefill), single and multi adapter | **Final** |
| [a100_2026-11-23_multi_v1/](a100_2026-11-23_multi_v1/README.md) | Multi-adapter kernels (RF1-MA) vs B3 / B4, r_max 64/128/256, Nsight bytes | **Final** |
| [a100_2026-11-23_paging/](a100_2026-11-23_paging/README.md) | Prefix paging: copy timings and residency-policy simulation | **Final** |
| [vllm_multi_2026-11-24/](vllm_multi_2026-11-24/) | Multi-adapter + paging inside vLLM 0.32: correctness, rank vs GPU time | **Final** |
| [e2e_2026-11-24/](e2e_2026-11-24/README.md) | End-to-end vLLM serving, 0.5B and 7B | **Final** |
| [e2e_2026-11-24_rankskip_l40s/](e2e_2026-11-24_rankskip_l40s/README.md) | Rank skipping under CUDA graphs (`rf2_index`): correctness and break-even, L40S | **Final** (checks, not headline numbers) |
| [e2e_2026-11-24_smoke_l40s/](e2e_2026-11-24_smoke_l40s/) | E2E smoke run and server memory | Kept: cited by `e2e_2026-11-24` |
| [h200_2026-11-03_vllm/](h200_2026-11-03_vllm/README.md) | Stage 1 inside vLLM: fast launch path, correctness gate vs stock, step time | **Final** (only run of this experiment) |
| [quality_2026-11-24/](quality_2026-11-24/) | Quality vs rank, Matryoshka training | **Final** (in progress) |
| [a100_2026-11-06/](a100_2026-11-06/SUMMARY.md) | Kernels after the first tuning, RF1 ablation | Kept: `a100_2026-11-15/COMPARE_NOV06.md` compares against it |
| [h200_2026-11-03_multi/](h200_2026-11-03_multi/README.md) | Multi-adapter kernels on H200 | Kept: `a100_2026-11-23_multi_v1/build_tables.py` reads its raw data (table 11) |
| [RF1_HISTORY.md](RF1_HISTORY.md), [RF2_HISTORY.md](RF2_HISTORY.md) | How RF1 and RF2 got to the final designs, across all runs | History |
| [ablations/](ablations/README.md) | Superseded runs: October H200/A100 sweeps, 5 Nov RF2 study, B4 on H200, the old multi-adapter kernels, profiling, slide tables | Not final |
| `raw/` | Raw sweep CSVs (not in git) | |

## Where things stand (15 Nov, final)

* **RF2, main kernel `rf2_ranges`** (rank-sorted batch, one RF1 launch per bucket, concurrent
  streams): beats B1 in 193 of 198 mixed-rank workloads, 1.85× geomean (1.67–2.03× by r_max and
  phase). It beats RF1 by 1.09–1.26× at r_max 64 and 128 and 1.75–1.91× at 256. The 5 losses are
  at r_max 256 on `low_frac_25` / `low_frac_50`, where most tokens are at full width.
* **RF1** beats B1 by 1.7–1.8× at r_max 64 and 1.5–1.7× at 128. At r_max 256 it ties B1 on
  prefill (1.01×) and trails on decode (0.88×). With every token at full width it is 372 vs 355 µs.
* The retune that adds the loop expand is in. The rank-chunk expand and batch-dependent lookups for
  segment and bucketed were tried and not kept (see the 15 Nov summary).
* Not counted: host time to build the plan. Per-bucket launches under CUDA graphs need one graph
  per bucket layout.
