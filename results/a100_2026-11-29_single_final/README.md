# Single-adapter rerun on the final kernels, A100 80GB PCIe, 2026-11-29

These are the single-adapter (Matryoshka, per-request rank) kernels on the final code.

- **Code:** worktree `wt/newmultiadapter`, branch `pratham/newmultiadapter` at `1eb19c0`. That is the commit of the final multi-adapter sweep, `../a100_2026-11-27_multi_final`.
- **GPU:** NVIDIA A100 80GB PCIe.
- **Timing:** fp16, add mode, CUDA-graph replay, L2 flush, median of 30 reps x 20 replays per seed. Medians are taken over seeds 0-2.
- **Data:** every raw CSV has 0 errors and 0 NaN.

## Jobs

| job | what | result |
|---|---|---|
| 7417688 | smoke (A100 40GB) | All tests passed: `test_correctness` 2023 (37 skipped), `test_kernel_features` 204, `test_launch_plan_vs_splitk_pass` 460, `test_slora_bgmv` 511, `test_vllm_ops` 5, `test_sweep_config` 29. Mini-sweeps clean. |
| 7418263 | 15 Nov configs (`rf2_ideal_bound`, `rf2_ideal`, `rf2_skew`), tuned table on | `raw/*-t1.csv` |
| 7418264 | the same configs, `RANKFUSE_TUNED=0` | `raw/*-t0.csv` |
| 7418265 / 66 | model shapes, r_max 64 / 128 | `raw/single_shapes_r{64,128}-t1.csv` (+ `-prepare.csv`, host costs) |
| 7418267 | model shapes, r_max 256 | CUDA OOM after 2h41m in the last cell (32x256 prefill, `low_frac_90`). 13,140 of 13,440 rows were written. No prepare CSV. |
| 7431140 | rerun of that whole cell in a fresh process (`MODE=rest`) | `raw/single_shapes_r256-t1-rest.csv`, 480 rows. `build_single.py` uses these rows for the cell in place of the partial ones. |

The OOM happened about 2.7 h into one long process, when it had 75 GB allocated. The same cell ran fine as a fresh 28-minute job.
This suggests memory builds up inside a long `run_sweep.py` process, which is worth checking before the next long sweep.

## Results (`TABLES.md`, tables T1-T8; built by `build_single.py`)

### 1. The 15 Nov results reproduce (T1, T2)

- **Same workloads:** the 198 rank-sorted 4096x4096 workloads from 15 Nov, which was `afc6600` plus the tuned table.
- **Timing drift:** new/old time is within 1% on gmean for every kernel and r_max. B1, the drift control, is at 1.001–1.004.
- **Headline:** rf2_ranges vs B1 is 1.86x, with 3 of 198 workloads < 0.95x. On 15 Nov it was 1.85x with 5 of 198.

| r_max | phase | rf2_ranges vs B1 | 15 Nov | rf2_ranges vs RF1 | RF1 vs B1 |
|---|---|---|---|---|---|
| 64 | prefill | 1.87x | 1.87x | 1.09x | 1.72x |
| 64 | decode | 1.99x | 1.96x | 1.12x | 1.77x |
| 128 | prefill | 2.03x | 2.03x | 1.21x | 1.68x |
| 128 | decode | 1.92x | 1.92x | 1.27x | 1.51x |
| 256 | prefill | 1.77x | 1.76x | 1.77x | 1.00x |
| 256 | decode | 1.68x | 1.67x | 1.92x | 0.87x |

### 2. Tuned table on vs off (T3)

`RANKFUSE_TUNED=0` falls back to the default launch rules. The figures below are time(off) / time(on).

- **The table helps most kernels, more at higher r_max:**
  - rf1_fused: 1.04x / 1.41x / 1.63x at r_max 64 / 128 / 256;
  - rf2_ranges: 1.04x / 1.24x / 1.37x;
  - rf2_index and rf2_segment: 1.03x / 1.16–1.18x / 1.32x.
- **Exception, rf2_bucketed_tuned:**
  - 1.01x at r_max 64 and 1.03x at 128;
  - 0.96x at r_max 256, where the table makes 83 of 156 workloads slower;
  - its bucket settings in `tuned_a100.py` should be retuned for r_max 256.
- **Control:** B1 is unaffected (1.00x).

### 3. Model shapes: Qwen2.5-7B and Llama-3.1-8B projections (T4-T7)

- **Shapes:** 8 projections (`q7_o`, `kv7`, `gate_up7`, `down7`, `l8_q_o`, `l8_k_v`, `l8_gate_up`, `l8_down`).
- **Batches:** decode with 1, 8, 32, 128 or 256 requests; prefill with 16x128 and 32x256 tokens.
- **Rank mixes:** `uniform`, `skew_low` and `low_frac_90`. `all_max`, where every token is at r_max, is shown separately.
- **Baselines:** B1 padded, B3 (vLLM 0.32 punica ops) and B4 (S-LoRA bgmv, copies and shared).
- **Batch order:** rf2_ranges, segment and bucketed run on rank-sorted batches; RF1 and rf2_index run on random order. Baselines run in the same order as the kernel they are compared with.

**rf2_ranges, mixed-rank batches** (gmean speedup; in brackets, workloads < 0.95x out of workloads):

| r_max | phase | vs B1 | vs B3 (vLLM) | vs B4 copies | vs B4 shared |
|---|---|---|---|---|---|
| 64 | decode | 1.96x [0/120] | 2.26x [0/120] | 2.58x [0/120] | 2.56x [0/120] |
| 64 | prefill | 1.74x [0/48] | 2.06x [0/48] | 16.8x [0/48] | 16.9x [0/48] |
| 128 | decode | 1.73x [0/120] | 2.56x [0/120] | 3.04x [9/120] | 3.09x [9/120] |
| 128 | prefill | 1.85x [0/48] | 3.20x [0/48] | 30.3x [0/48] | 31.6x [0/48] |
| 256 | decode | 1.45x [5/120] | 3.08x [0/120] | 3.77x [11/120] | 3.94x [10/120] |
| 256 | prefill | 1.82x [0/48] | 5.08x [0/48] | 53.1x [0/48] | 56.3x [0/48] |

- **Against vLLM (B3):** never slower in any mixed-rank batch.
- **Against S-LoRA (B4):** the losses are small decode batches.
  - At decode-1, rf2_ranges vs B4-copies is 1.26x / 1.21x / 1.18x at r_max 64 / 128 / 256 on gmean, but 7 of 24 batches lose at r_max 128 and 256.
  - From decode-32 up, B4 never wins (T7).
- **Against B1 at r_max 256:**
  - the gap is smallest on the `down` projections: 1.13x on `down7` decode (4 of 15 batches slower) and 1.24x on `l8_down` (T5);
  - RF1 alone loses to B1 there: 1.27x decode with 42 of 120 batches slower, and 1.01x prefill. This is the r_max 256 weakness 15 Nov reported; rf2_ranges' rank grouping is what fixes it.
- **Every token at r_max (`all_max`, T6), where no rank work can be skipped:**
  - r_max 64 and 128: rf2_ranges still beats B1, 1.49–2.04x, and every baseline, apart from B4 on 6–7 of 40 decode batches at r_max 128.
  - r_max 256 prefill: B1's dense GEMM wins, at **0.82x with 13 of 16 batches slower**. Decode is about even, 1.07x with 18 of 40 slower.
  - At full width a single dense GEMM is the right kernel. A dispatcher could fall back to it when the batch's mean rank is close to r_max.
- **Host-side cost (T8; r_max 64 and 128 only, since the r256 job died before writing it):**
  - rf2_ranges needs a host range plan: 110–160 us median per batch, 450 us worst case.
  - vLLM's B3 metadata preparation costs 530–590 us.
  - RF1 preparation costs 36 us.
  - These run once per batch, outside the timed kernel.

## Files

- `scripts/single_job.sbatch` (modes smoke, nov15, shapes, rest) and the configs in `scripts/configs/`.
  - The 15 Nov configs are unchanged.
  - `single_shapes_r{64,128,256}.yaml`, plus `single_shapes_r256_rest.yaml` for the rerun.
- `build_single.py` builds `tables/T*` and `TABLES.md`. The 15 Nov reference is `../a100_2026-11-15/raw_medians.csv`, keyed by sweep, as 15 Nov counted it.
- `raw/` holds the raw CSVs (21 MB). Keep these out of git.
- `source/logs/` holds slurm logs, environment dumps and pytest junit XML.
