# Benchmark scripts for ablations and superseded experiments

Run them from the repo root, as before (for example, `python bench/ablations/sort_cost.py ...`).

| Script | What it measured | Superseded by / results |
|---|---|---|
| `profile_components.py` | RF1/RF2 component timings with `rankfuse/kernels/ablations/profiling_variants.py` | Profiling study (`results/ablations/h200_ice_2026-11-01`) |
| `sort_cost.py` | Cost of sorting a batch by rank | `bench/mixed_prepare_cost.py` (per-step sort/prepare cost in the mixed results) |
| `flush_timing_check.py` | Where small-batch timing error comes from. Set the L2-flush method used by `run_sweep.py`. | Method check, no results table |
| `multi_adapter_sweep.py`, `multi_adapter_ncu_driver.py` | H200 multi-adapter sweeps and Nsight runs of the old `rankfuse_ma` kernels and `baselines/ablations/multi.py` | `bench/run_multi_sweep.py` (results `a100_2026-11-23_multi_v1`) |
| `sim_sweep.py` | First residency-policy simulator sweep (`rankfuse/paging/sim.py`) | `bench/paging_sim_sweep.py` (`rankfuse/paging/policy_sim.py`, results `a100_2026-11-23_paging`) |
| `h2d_timing.py` | H200 pinned H2D copy timings | `bench/paging_timing.py` (A100, `a100_2026-11-23_paging`) |

Kept in `bench/` though they also run ablations:
- `rf1_ablation.py`: the RF1 ablation. `tune_blocks.py`, which produced the final tuned table, imports its `settings`.
- `model_harness.py` / `model_forward.py`: the whole-model eager timings that `results/h200_2026-11-03_vllm` cites.
