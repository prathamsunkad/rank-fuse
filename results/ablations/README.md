# Superseded and ablation-only results

These runs used earlier kernels or setups, or answered a one-off question. Later runs, listed in
[../README.md](../README.md), replace them as the reported numbers. They are kept for the history
(`../RF1_HISTORY.md`, `../RF2_HISTORY.md`) and so the ablation tables can be checked.

| Folder | What it measured | Superseded by |
|---|---|---|
| [h200_2026-10-25/](h200_2026-10-25/README.md) | H200: RF1 design steps, RF1 vs B1 / B3, first RF2 versions (`rf2_splitk`, `rf2_segment`, `rf2_bucketed`), whole-model and vLLM step time, B2 | `a100_2026-11-15` (kernels), `h200_2026-11-03_vllm` and `e2e_2026-11-24` (model level) |
| [a100_2026-10-26/](a100_2026-10-26/ALL_ROWS.md) | A100 sweeps at r_max 64/128, B1/B2 vs RF1/RF2 (`rf2_segment`), H200 shapes replayed | `a100_2026-11-15` |
| [a100_2026-11-05/](a100_2026-11-05/SUMMARY.md) | RF2 on controlled mixes before the tuned table: overhead, skew, the ordering assumptions, diagnostics | `a100_2026-11-06`, then `a100_2026-11-15` |
| [h200_2026-10-30_b4_slora/](h200_2026-10-30_b4_slora/README.md) | B4 (S-LoRA bgmv) vs RankFuse, H200, r_max 64 | A100 B4 comparisons in `a100_2026-11-23_multi_v1` and `a100_2026-11-23_mixed` |
| [h200_2026-11-11_multi_adapter/](h200_2026-11-11_multi_adapter/README.md), [h200_2026-11-12_multi_adapter/](h200_2026-11-12_multi_adapter/README.md) | Old multi-adapter kernels (`rankfuse/kernels/ablations/rankfuse_ma.py`) vs `b*_ma` baselines, Nsight, H2D, simulator | `a100_2026-11-23_multi_v1` (kernels), `a100_2026-11-23_paging` (H2D and simulator) |
| [h200_ice_2026-11-01/](h200_ice_2026-11-01/), [h200_ice_2026-11-11/](h200_ice_2026-11-11/) | Job status and environment dumps for the profiling chain and the 11 Nov run | Bookkeeping only |
| [slides/](slides/) | H200 RF1/RF2 tables formatted for slides (from `h200_2026-10-25`) | |
| `build_tables.py` | Rebuilds `h200_2026-11-12_multi_adapter/` tables (was `build_tables.py` at the repo root) | |
