# Kernel comparison variants and superseded designs

Nothing in this folder runs in the vLLM plugin. `rankfuse_rf2_segment.py` and
`rankfuse_rf2_bucketed.py` are comparison columns in the final kernel tables; they are still imported
by `rankfuse/kernels/__init__.py`, so their registry names work in configs and tests.

## What is final (in `rankfuse/kernels/`)

| File | Used by |
|---|---|
| `splitk.py` | The split-K engine: the kernel pair (`_splitk_shrink_kernel` / `_splitk_expand_kernel`) every final kernel launches, `check_call` / `launch` / `splitk_pass`, the launch settings, the multi-adapter MULTI mode (section 7) and `RF1Launcher`, the Stage 1 vLLM op (section 8). |
| `rankfuse_rf1.py` | `rf1_fused`: RF1, the fusion control against B1. |
| `rankfuse_rf2_index.py` | `rf2_index`: rank skipping through a sorted index. The vLLM rank-skip mode runs the same kernels (`rankfuse/integration/rank_skip.py`). |
| `rankfuse_rf2_ranges.py` | `rf2_ranges`: the main RF2 in the final kernel sweeps and in mixed batching. |
| `rankfuse_multi.py` | RF1-MA / RF2-MA, used by the vLLM multi-adapter op (`rankfuse/integration/multi_ops.py`). `rf2_ma_bucketed*` and `*_legacy` are comparison columns that stay in this file. |
| `tuned_a100.py`, `_common.py` | Launch-setting table and shared helpers. |

## What is here

| File | What it is | Why it isn't final |
|---|---|---|
| `rankfuse_rf2_segment.py` | `rf2_segment`: per-block rank buckets over the batch's own order; `rf2_segment_fw`, `rf2_probe_read`, `rf2_probe_branch`: controls and diagnostics | A comparison column. `rf2_index` (sorted index) and `rf2_ranges` (sorted rows) skip more work. |
| `rankfuse_rf2_bucketed.py` | `rf2_bucketed(_tuned, _seq)`: one launch per rank bucket through that bucket's index, from a per-step CPU plan | A comparison column; its CPU plan makes it not CUDA-graph-safe. |
| `rankfuse_ma.py` | The first multi-adapter kernels | Replaced by the MULTI mode of `splitk.py` (`rankfuse_multi.py`). Not registered by default. |

The earliest designs (`rf1_masked`, `rf2_ragged`, `rf2_splitk`, and the one-kernel `rf1_single` /
`rf2_fused`) were removed from the code; `results/RF1_HISTORY.md` and `results/RF2_HISTORY.md`
describe them, and they remain in git history.
