# Kernel ablations and superseded designs

Nothing in this folder runs in the final results or in the vLLM plugin. The files are kept so that
the ablation tables and the earlier results can be rerun. The registered ones are still imported
by `rankfuse/kernels/__init__.py`, so their registry names work in configs and tests as before.

## What is final (in `rankfuse/kernels/`)

| File | Used by |
|---|---|
| `rankfuse_fused.py` | The split-K kernel pair (`_splitk_shrink_kernel` / `_splitk_expand_kernel`) that every final kernel launches, `rf1_fused`, and `RF1Launcher`, the Stage 1 vLLM op. The one-kernel `rf1_single` / `rf2_fused` (sections 3-4 of its docstring) are ablations that stay in this file. |
| `rankfuse_rf2_index.py` | `rf2_index`: rank skipping through a sorted index. The vLLM rank-skip mode runs the same kernels (`rankfuse/integration/rank_skip.py`). |
| `rankfuse_rf2_ranges.py` | `rf2_ranges`: the main RF2 in the final kernel sweeps (`results/a100_2026-11-15`) and in mixed batching |
| `rankfuse_multi.py` | RF1-MA / RF2-MA, used by the vLLM multi-adapter op (`rankfuse/integration/multi_ops.py`). `rf2_ma_bucketed*` and `*_legacy` are ablations that stay in this file. |
| `tuned_a100.py`, `_common.py` | Launch-setting table and shared helpers |

## What is here

| File | What it is | Why it isn't final |
|---|---|---|
| `rankfuse_mask.py` | `rf1_masked`: the first RF1, one kernel, one output tile per program | It recomputes the shrink for every column tile. Replaced by the split-K `rf1_fused`. |
| `rankfuse_ragged.py` | `rf2_ragged`: the first RF2, `rf1_masked`'s layout over a rank-sorted order | Same layout problem. Replaced by the split-K RF2 variants. |
| `rankfuse_rf2_splitk.py` | `rf2_splitk`: the first sorted split-K RF2 | Superseded by `rf2_index` / `rf2_ranges` on the shared kernels. It's still used by `bench/model_harness.py` (backend `rf2sk`). |
| `rankfuse_rf2_segment.py` | `rf2_segment` (+ `_fw`, `rf2_probe_read`, `rf2_probe_branch`): rank skipping over batch order | The full-width and probe controls for measuring the cost of skipping. `rf2_ranges` / `rf2_index` replaced it as the reported RF2. Still a comparison column in the 15 Nov and mixed tables. |
| `rankfuse_rf2_bucketed.py` | `rf2_bucketed` (+ `_tuned`, `_seq`): one launch per rank bucket from a per-step CPU plan | It can't run under CUDA graphs. `rf2_ranges` replaced it. Still a comparison column in the mixed tables. |
| `rankfuse_ma.py` | `rf1_ma_flat` / old paged `rf1_ma`: the first multi-adapter kernels | Replaced by `rankfuse_multi.py` on the shared split-K kernels. Used only by the H200 multi-adapter runs in `results/ablations/h200_2026-11-1{1,2}_multi_adapter`. |
| `profiling_variants.py` | Timing-only RF2 variants for the component-profiling study | Not registered, not correctness-checked. Used by `bench/ablations/profile_components.py`. |
