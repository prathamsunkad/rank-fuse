# Standard multi-LoRA kernel benchmark (S-LoRA / Punica style), A100 80GB PCIe, 2026-11-29

Every adapter has **one fixed rank**, so this setting has no per-request rank and nothing Matryoshka-specific.
It asks whether RankFuse's multi-adapter kernels are competitive on the standard multi-LoRA benchmark,
where the baselines were designed to win.

- **Code:** worktree `wt/newmultiadapter`, branch `pratham/newmultiadapter` at `1eb19c0` (kernels `e47a27c`, the same as `../a100_2026-11-27_multi_final`).
- **GPU:** NVIDIA A100 80GB PCIe.
- **Jobs:** 7417906 (`fixed_low`, 35 min) and 7417907 (`fixed128_mixed`, 40 min).
- **Correctness smoke:** job 7416465 on an A100 40GB. `scripts/check_standard.py` checks every implementation against `b0_multi` (rel. max err < 2e-2) and passed.
- **Data:** 31,416 timed rows, 0 errors, 0 NaN. The 336 unsupported rows are listed in S7.

## Setup (`scripts/run_standard_sweep.py`, configs in `scripts/configs/`)

- **Rank configurations:**
  - `fixed_8`, `fixed_16`, `fixed_32`, `fixed_64` and `fixed_128`: every adapter has that rank.
  - `mixed_8_16_32_64` and `mixed_8_16_32_64_128`: each adapter's rank is drawn uniformly from the set, as in S-LoRA. Every token runs at its adapter's rank.
- **Punica's four batch-to-adapter distributions**, for a batch of n requests:
  - `distinct`: n adapters, one request each.
  - `uniform`: ceil(sqrt n) adapters with equal request counts.
  - `skewed`: Zipf(alpha 1.5) over n adapters.
  - `identical`: one adapter for the whole batch.
- **Pool:** 256 adapters per (seed, shape, rank config), with pages shuffled.
- **Grid:**
  - shapes: the same 9 as the final sweep (Qwen2.5-0.5B, Qwen2.5-7B and 4096x4096);
  - tokens: decode with 1, 8, 32, 128 and 256 requests; prefill with 16x128 and 32x256 tokens;
  - seeds 0, 1 and 2.
- **Timing:** the same as the final sweep. CUDA-graph replay, L2 flush, and the median of 7 reps x 20 replays.
- **Fairness of the baselines:**
  - The baselines see the pool at exactly the configuration's maximum rank. For example, `fixed_8` gives a width-8 pool to B3 (vLLM pads to `max_lora_rank`) and to B4-shared.
  - B1 and B4-copies use each adapter's own rank.
  - RankFuse reads storage rounded up to its page size of 16, but masks the rows past each token's rank.
  - So no baseline pays for padding that a real deployment of the same pool would not pay for.
- **Unsupported:** B4 cannot run k_v (896→128) when any adapter has rank 128, which is a width ≥ min(h_in, h_out). Those rows are excluded, so the "vs best" figure for k_v at rank 128 is computed against B1 and B3 only.

## Results (`STANDARD.md`, tables S1-S7; speedup = time(baseline) / time(impl), gmean)

`rf1_ma` and `rf2_ma_splitk` stay within a few percent of each other everywhere (S1). The figures below are for
`rf2_ma_splitk`. "Best" means the fastest baseline for each individual batch.

### Headline (S1): gmean speedup vs the best baseline

| rank config | decode | prefill |
|---|---|---|
| fixed_8 | 1.05x | 1.70x |
| fixed_16 | 1.19x | 1.33x |
| fixed_32 | 1.17x | 1.49x |
| fixed_64 | 1.14x | 1.86x |
| fixed_128 | 1.15x | 1.75x |
| mixed {8..64} | 1.32x | 2.06x |
| mixed {8..128} | 1.51x | 2.72x |

### Against each baseline

- **B1 (per-adapter loop):** 3.8–33x faster at every rank configuration.
- **B3 (vLLM punica-style, padded):**
  - decode 1.48–2.24x, prefill 1.33–2.75x;
  - RankFuse wins most clearly on the mixed pools, where B3 pads every adapter to the largest rank.
- **B4 (S-LoRA):**
  - prefill 3.5–33x faster;
  - decode 1.07x at `fixed_8`, rising to 1.6–2.2x at higher and mixed ranks;
  - B4 is the best baseline on decode in most batches (S5).

### Where we lose (S3, S6)

302 of 1,764 (rank config, distribution, shape, tokens) cells are < 0.95x vs the best baseline.

- **Small-batch decode against B4 (255 of the 302):**
  - Most losing cells are decode-1 (163) or decode-8 (92), against B4-copies or B4-shared.
  - At decode-1 the gmean speedup vs the best baseline is 0.96x at `fixed_8`, 0.93x at `fixed_32`, 0.84x at `fixed_64` and 0.80x at `fixed_128`.
  - Example: at rank 128, decode-1 takes about 14 us vs B4's 9–10 us. This is the same B4 decode-1 loss the final sweep showed, and the next item to fix.
- **`fixed_8` mid-size decode:** 0.93–0.97x at decode-8 and decode-32 vs B4. At rank 8 the LoRA work is tiny, and B4's launch is cheaper.
- **`fixed_128` on gate_up7 (3584→18944) vs B3:**
  - prefill gmean 0.91x (15 of 24 batches slower);
  - decode-256 with `identical` 0.46x (91 us vs B3's 41 us).
  - With one adapter at full rank 128 on the widest shape, B3's dense GEMM path beats the shared split-K kernel. This needs a look: the `identical` + large-batch case should route to a dense path.
- **Prefill:** prefill never loses except at `fixed_128` (gate_up7 above, plus 6 of 24 batches on gate_up).
- **By distribution:** losses are spread over all four (distinct 97, uniform 72, skewed 71, identical 62). The distribution matters less than tokens x rank.

### Mixed ranks are where RankFuse pulls ahead

`mixed_8_16_32_64_128` gives decode 1.51x and prefill 2.72x vs the best baseline, and vs B3 2.24x and 2.75x.
The baselines must pad or expand to the largest rank in the pool. RankFuse reads each adapter's own rank.

## Fixed-rank slice of the final Matryoshka sweep (`ALLMAX.md`, `allmax_slice.py`)

The `all_max` rank mix of `../a100_2026-11-27_multi_final/raw` puts every request at r_max, so each adapter has one fixed
rank. That makes it the same kind of comparison at r_max 64, 128 and 256, over that sweep's adapter counts and popularities.

- At r_max 64: `rf2_ma_splitk` is 1.50x vs B3 and 1.62x vs B4-copies on decode, with 369 of 1,350 decode batches slower than B4-copies.
- Full tables: A1–A3 in `ALLMAX.md`.

## Files

- `scripts/`:
  - the runner, the correctness check, `standard_job.sbatch` and the configs;
- `source/logs/`: slurm and environment logs.
- `raw/standard-{fixed_low,fixed128_mixed}.jsonl`: 31,752 rows including the unsupported ones. Keep these out of git (24 MB).
- `build_standard.py` builds `tables/S*` and `STANDARD.md`.
- `allmax_slice.py` builds `tables/A*` and `ALLMAX.md`.
