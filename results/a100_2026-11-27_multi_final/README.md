# Multi-adapter sweeps on the final kernels, A100 80GB PCIe, r_max 64 / 128 / 256 (2026-11-27)

This rerun repeats the v1 sweep (`results/a100_2026-11-23_multi_v1/`) on the **final** kernels: Tony's shared split-K kernels in `rankfuse_fused.py`, MULTI mode. It uses the same grid, seeds, ordering and timing as v1, so the paper's kernel section can use one kernel version.

- The tables come from two scripts:
  - `build_tables.py`, a copy of v1's builder with only `RF2` / `ALL_IMPLS` changed; it writes `tables/00-12, S1-S4` and `ALL_TABLES.md`;
  - `compare.py`, new; it writes `tables/C1-C8` and `COMPARE.md`.
- Rebuild with `python3 build_tables.py && python3 compare.py`. `compare.py` reads v1's raw data from `~/scratch/rankfuse/rank-fuse/results/a100_2026-11-23_multi_v1/raw/`, or from a path given as an argument.

## Exact conditions

| | |
|---|---|
| GPU | `NVIDIA A100 80GB PCIe` (sm 8.0, 108 SMs, 79.3 GiB, Triton max_shared_mem 166912 B), driver 615.71.09, max clocks 1410 MHz SM / 1512 MHz memory |
| Node | atl1-1-01-005-15-0 (the node v1's sweeps ran on), partition coc-gpu, account cse, QOS coc-ice |
| Software | torch 2.13.0+cu130 (CUDA 13.0), Triton 3.7.1, vLLM 0.32.0 (B3), Nsight Compute 2026.3.0 |
| Code | worktree `wt/newmultiadapter`, branch `pratham/newmultiadapter` at `1eb19c0`; the last kernel change is `e47a27c`. No uncommitted tracked diff in any job. sha256 prefixes: `rankfuse_fused.py` 6c686e67f2046e02, `rankfuse_multi.py` 9f2b7cc608977513, `bgmv_config.h` bc4f01aa9745e302 (B4 widths 128/256 present). `PYTHONPATH` = the worktree; `rankfuse.__file__` was checked to resolve into it (`source/logs/env-*.txt`) |
| S-LoRA ext | built for sm_80 and sm_90 in `~/scratch/rankfuse/torch_ext/final_sweep` |
| Timing | as v1: CUDA-graph replay of one prepared call; metadata built outside timing; L2 flushed before each rep; median of 7 reps × 20 replays (p20/p80 in raw), warmup 10 |
| Seeds | 0, 1, 2, with v1's grid order (`order: weights`); every batch key matches v1 one for one |
| Bandwidth ref. | 1.935 TB/s |

**Tuned table.** Every implementation ran at its defaults (neither `RANKFUSE_TUNED` nor `RANKFUSE_MULTI_TUNED` was set).

- `rankfuse_fused.TUNED` (`tuned_a100.py`, 12 entries, tuned on `NVIDIA A100 80GB PCIe`) was loaded and matches this GPU. Only code that calls `rankfuse_fused._config` uses it:
  - `rf2_ma_bucketed`, one `_config` per width;
  - the single-adapter paths, which this sweep does not run.
- The MULTI-mode tiles behind `rf1_ma`, `rf2_ma_splitk` and `rf2_ma_widths` did not use the tuned table. The log shows `rankfuse_multi.MULTI_TUNED=False`, so they use `multi_config`'s legacy settings, with `MULTI_SPLIT_RULE=True`.

## Jobs

| Job | What | Ran | Result |
|---|---|---|---|
| 7385227 | smoke: 7 test files, extension build, mini-sweep (r_max 256, 24 batches × 9 impls) | A100-PCIE-40GB, 2026-11-27 14:08, 18 min | all passed: correctness 6742 (+24 skipped), graphs 56, slora_bgmv 511, rmax 4166 (+192 skipped), multi_v2 596, multi_v2_rf2 1727, multi_v2_replay 25; mini-sweep 216 rows, 0 errors |
| 7387339 | sweep, r_max 64 | 15:00, 1h23m (v1 1h17m) | 51,030 rows, 0 errors |
| 7387340 | sweep, r_max 128 | 16:23, 1h46m (v1 1h40m) | 49,770 rows, 0 errors |
| 7387341 | sweep, r_max 256 | 18:09, 2h44m (v1 2h36m) | 49,770 rows, 0 errors |
| 7387342 | Nsight Compute bytes | 20:52, 18 min | 48 CSVs, 0 failures |

**Implementations.**
- Final kernels: `rf1_ma` and `rf2_ma_splitk`.
- RF2 alternatives: `rf2_ma_widths` and `rf2_ma_bucketed`.
- `rf1_ma_legacy`: the old Stage 2 kernels that v1's `rf1_ma` ran on, rerun here as the link to v1.
- Baselines: `b1_multi`, `b3_multi`, `b4_multi_copies` and `b4_multi_shared`.
- Not run (v1 had them): `rf2_ma_segment` and `stage1_rf1_fused`. v1 table 07 is therefore empty here.

**Grid, as v1.**
- 9 shapes × adapters {1, 4, 16, 64, 256} × popularity {uniform, zipf} × rank mix {uniform, skew_low, all_max} × 7 token counts × 3 seeds, giving 5,670 batches per r_max.
- B4 can't run k_v (896→128) at r_max ≥ 128, so it has 630 fewer rows there.
- Configs are in `scripts/configs/multi_a100_final_r*.yaml`. They are v1's `bench/configs/multi_a100_r*.yaml` with only `name` and `impls` changed.

**Drift check.** The control implementations measured the same times as in v1 (table C7, gmean of time(final run) / time(v1 run) per batch):
- `rf1_ma_legacy` vs v1's `rf1_ma`: 1.000–1.003;
- B3: 1.000–1.002;
- B4-shared: 0.999–1.002.

So the differences below come from the kernels, not from the node or the run.

## Headline: speedup, gmean (min–max), and the number of batches more than 5% slower (speedup < 0.95x, as v1 counts it)

Table C1; the full version is S4 (rf1_ma) plus C1 (rf2_ma_splitk and v1).

**vs B3-multi**

| r_max | phase | final rf1_ma | final rf2_ma_splitk | v1 rf1_ma |
|---|---|---|---|---|
| 64 | decode | 2.33x (0.88–15.7); 8/4050 | 2.30x (0.87–18.5); 12/4050 | 2.52x; 6/4050 |
| 64 | prefill | 2.20x (1.20–7.94); 0/1620 | 2.27x (1.21–8.53); 0/1620 | 2.29x; 0/1620 |
| 128 | decode | 2.63x (0.54–15.5); 41/4050 | 2.66x (0.49–16.8); 42/4050 | 2.78x; 44/4050 |
| 128 | prefill | 2.47x (0.77–13.3); 27/1620 | **2.76x** (0.72–15.8); 41/1620 | 2.36x; 59/1620 |
| 256 | decode | 2.78x (0.27–20.0); 193/4050 | 2.92x (0.27–20.7); 189/4050 | 2.95x; 189/4050 |
| 256 | prefill | 1.87x (0.39–26.1); 307/1620 | **2.42x** (0.38–32.0); 200/1620 | 1.85x; 307/1620 |

**vs B4 (copies / shared) and B1**

| r_max | phase | rf1_ma vs B4 copies | rf1_ma vs B4 shared | splitk vs B4 copies | splitk vs B4 shared | rf1_ma vs B1 | splitk vs B1 |
|---|---|---|---|---|---|---|---|
| 64 | decode | 1.69x; 399/4050 | 1.73x; 359/4050 | 1.67x; 543/4050 | 1.71x; 487/4050 | 8.46x; 0 | 8.35x; 0 |
| 64 | prefill | 16.9x; 0 | 17.1x; 0 | 17.4x; 0 | 17.6x; 0 | 6.79x; 0 | 7.00x; 0 |
| 128 | decode | 1.94x; 488/3600 | 2.05x; 424/3600 | 1.96x; 525/3600 | 2.08x; 471/3600 | 6.69x; 0 | 6.76x; 0 |
| 128 | prefill | 22.7x; 0 | 23.2x; 0 | 25.5x; 0 | 26.0x; 0 | 4.79x; 0 | 5.35x; 0 |
| 256 | decode | 2.00x; 519/3600 | 2.22x; 449/3600 | 2.12x; 512/3600 | 2.34x; 453/3600 | 4.54x; 189/4050 | 4.76x; 109/4050 |
| 256 | prefill | 18.5x; 0 | 19.1x; 0 | 24.2x; 0 | 25.0x; 0 | 2.08x; 63/1620 | 2.69x; 47/1620 |

v1 rf1_ma vs B4 copies / shared, decode: r64 1.83x / 1.87x (40 / 40 slower), r128 2.05x / 2.16x (356 / 332), r256 2.12x / 2.34x (446 / 389).

**By adapter count** (table C2). The speedup vs B3 grows with the number of adapters:
- r64 decode, rf1_ma: 1.67x at 1 adapter to 2.79x at 256;
- r256 decode, splitk: 1.81x to 3.60x.

The speedup vs B4 shrinks with the number of adapters:
- r64 decode, rf1_ma vs B4-shared: 1.99x to 1.46x;
- r256 decode: 2.56x to 1.72x.

The speedup vs B1 grows steeply, for example r64 decode from 2.41x to 17.5x. Prefill is flat across adapter counts.

## Is rf2_ma_splitk ever meaningfully slower than rf1_ma? (tables C3, C3b, C4)

Ratio = time(rf2_ma_splitk) / time(rf1_ma) per batch; above 1 means splitk is slower.

| r_max | phase | p5 | p50 | p95 | max | splitk > 5% slower | > 10% slower | splitk > 5% faster |
|---|---|---|---|---|---|---|---|---|
| 64 | decode | 0.941 | 1.012 | 1.087 | 1.824 | 721/4050 | 119 | 326 |
| 64 | prefill | 0.904 | 0.977 | 1.013 | 1.044 | 0/1620 | 0 | 464 |
| 128 | decode | 0.877 | 1.000 | 1.098 | 1.634 | 552/4050 | 192 | 806 |
| 128 | prefill | 0.719 | 0.894 | 1.073 | 1.104 | 258/1620 | 1 | 978 |
| 256 | decode | 0.727 | 1.001 | 1.055 | 1.761 | 254/4050 | 46 | 1205 |
| 256 | prefill | 0.532 | 0.761 | 1.016 | 1.043 | 0/1620 | 0 | 1009 |
| all | all | 0.697 | 0.998 | 1.073 | 1.824 | 1785/17010 | 358 | 4788 |

Summed over all batches, splitk's total time / rf1_ma's total time is 0.981 at r64, 0.910 at r128 and 0.793 at r256.

**Where splitk loses** falls into two groups.

1. **Small decode batches, by a few microseconds.**
   - Decode-1 and decode-8 account for 1012 of the 1785 batches where splitk is more than 5% slower. The p95 ratio there is 1.09–1.10.
   - The worst ratios are all decode-1 at rank 1–8: rf1_ma takes about 4.4–6 µs and splitk about 7.5–9.5 µs, a 1.4–1.8x ratio but a gap of about 3–4 µs.
   - `rf2_ma_widths` and `rf2_ma_bucketed` take the same ~8–9 µs there, so the extra time belongs to the RANK_SKIP path, not to the sort.
   - The median absolute gap over all splitk-slower batches is 0.9 µs.
2. **gate_up7 prefill-8192 at all_max, r128/256, by up to 94 µs (about 8%).**
   - At r128, 1.18 ms vs 1.27 ms.
   - splitk and widths match each other here and `rf2_ma_bucketed` matches rf1_ma. `rf1_ma_legacy` falls between them at r128 (1.26 ms) and is the fastest at r256 (3.66 ms, vs 3.78 ms for rf1_ma and 3.87 ms for splitk).
   - These are the largest absolute losses, but the ratio stays at or below 1.104.

Default kernel: splitk's median ratio is about 1.00. It is up to 1.3–1.9x faster on prefill at r ≥ 128 and on skewed ranks. Its losses are at most about 10% outside decode-1/8, and a few µs there. A per-phase switch (rf1_ma for decode with ≤ 8 tokens, splitk otherwise) would pick up most of rf1_ma's decode-1/8 wins.

## Do the v1 loss patterns still hold? (table C5)

**Wide gate_up (0.5B and 7B), 1–4 adapters, all_max ranks, vs B3: yes, unchanged.**

| r_max | v1 rf1_ma slower | final rf1_ma slower | final splitk slower |
|---|---|---|---|
| 64 | 6/168 | 8/168 | 10/168 |
| 128 | 55/168 | 51/168 | 59/168 |
| 256 | 105/168 | 108/168 | 108/168 |

- The worst case is the same as v1: gate_up7 decode-256, 1 adapter, all_max, r256. rf1_ma takes 208 µs and splitk 210 µs, against 57 µs for B3 (0.27x).
- Over all shapes at r256, splitk cuts the losses vs B3 from 500 to 389, almost all of them in prefill.

**Decode-1/8 vs B4: yes, and worse at r_max 64.** The final kernels have a larger fixed per-call cost.

| r_max | baseline | v1 rf1_ma slower | final rf1_ma slower | final splitk slower |
|---|---|---|---|---|
| 64 | B4 copies | 40/1620 | 395/1620 | 527/1620 |
| 64 | B4 shared | 40/1620 | 355/1620 | 473/1620 |
| 128 | B4 copies | 355/1440 | 478/1440 | 520/1440 |
| 128 | B4 shared | 332/1440 | 424/1440 | 469/1440 |
| 256 | B4 copies | 415/1440 | 464/1440 | 476/1440 |
| 256 | B4 shared | 381/1440 | 424/1440 | 434/1440 |

Median decode-1 time at all_max ranks, in µs:

| r_max | rf1_ma | rf2_ma_splitk | rf1_ma_legacy (≈ v1) | B4 shared | B3 |
|---|---|---|---|---|---|
| 64 | 10.75 | 11.26 | 9.42 | 9.47 | 14.46 |
| 128 | 14.13 | 14.39 | 13.16 | 10.29 | 18.12 |
| 256 | 20.84 | 21.35 | 19.40 | 12.65 | 24.65 |

- At r64 the legacy kernel tied B4 and the final kernels are about 1.3 µs slower. That ~14% moves several hundred batches past the 5% threshold.
- The worst case is unchanged: down7 decode-1 at r256 all_max, rf1_ma 41 µs vs B4-shared 20 µs.

## Final vs v1 kernel time on the same batch (table C7; gmean of time(final run) / time(v1 rf1_ma))

| r_max | phase | final rf1_ma | final rf2_ma_splitk |
|---|---|---|---|
| 64 | decode | 1.083 (p5 1.01, p95 1.18) | 1.097 |
| 64 | prefill | 1.041 | 1.010 |
| 128 | decode | 1.058 | 1.048 |
| 128 | prefill | 0.958 | **0.858** (p5 0.63) |
| 256 | decode | 1.062 | 1.012 (p5 0.76) |
| 256 | prefill | 0.995 | **0.769** (p5 0.52) |

This is the known trade, now measured on the full multi-adapter grid:
- the final kernels are slower at decode: rf1_ma by 6–8%, splitk by 1–10%;
- splitk is 14–23% faster on prefill at r ≥ 128.

## Nsight Compute (table 10): 4096², 16 adapters, uniform popularity and ranks, one prepared call

DRAM read MB against the ideal bytes:

| r_max | tokens | ideal | rf1_ma | rf2_ma_splitk | rf2_ma_widths | rf2_ma_bucketed | rf1_ma_legacy | B3 | B4 copies | B4 shared |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 32 | 8.52 | 8.3 (0.98x) | 8.3 (0.98x) | 8.3 (0.98x) | 10.8 (1.27x) | 8.3 (0.98x) | 29.9 (3.51x) | 12.0 (1.40x) | 10.2 (1.20x) |
| 64 | 128 | 16.78 | 16.0 (0.95x) | 16.0 (0.95x) | 15.9 (0.95x) | 21.7 (1.29x) | 16.0 (0.95x) | 79.8 (4.76x) | 26.8 (1.60x) | 17.4 (1.04x) |
| 128 | 32 | 15.20 | 15.1 (0.99x) | 15.1 (0.99x) | 15.1 (0.99x) | 17.0 (1.12x) | 15.1 (0.99x) | 57.2 (3.76x) | 18.1 (1.19x) | 19.3 (1.27x) |
| 128 | 128 | 30.41 | 29.9 (0.98x) | 29.9 (0.98x) | 29.6 (0.97x) | 41.2 (1.36x) | 29.9 (0.98x) | 163.7 (5.38x) | 45.5 (1.50x) | 32.6 (1.07x) |
| 256 | 32 | 29.62 | 29.7 (1.00x) | 29.6 (1.00x) | 29.5 (1.00x) | 33.9 (1.14x) | 29.7 (1.00x) | 118.1 (3.99x) | 34.5 (1.17x) | 38.8 (1.31x) |
| 256 | 128 | 55.57 | 55.7 (1.00x) | 55.5 (1.00x) | 54.9 (0.99x) | 78.6 (1.41x) | 55.8 (1.00x) | 337.9 (6.08x) | 85.4 (1.54x) | 108.8 (1.96x) |

- The final `rf1_ma` and `rf2_ma_splitk` read the ideal bytes (0.95–1.00x), as v1's rf1_ma did.
- Every v1 implementation matches its v1 byte count to within 0.3 MB (≤ 0.5%). The final kernels' bytes equal the legacy kernels' bytes.
- B3 reads 3.5–6.1x the ideal, B4 1.04–1.96x and rf2_ma_bucketed 1.12–1.41x.

**Fraction of 1.935 TB/s** from the sweep timings (ideal bytes / median time; table C8 at 4096², 16 adapters, uniform; table 08b by token count):

| r_max | decode-32 | decode-128 | decode-256 | prefill-2048 | prefill-8192 |
|---|---|---|---|---|---|
| 64 | rf1 25% / splitk 25% | 35 / 36% | 39 / 39% | 52 / 54% | 63 / 67% |
| 128 | 30 / 31% | 38 / 40% | 39 / 40% | 35 / 43% | 41 / 52% |
| 256 | 31 / 34% | 39 / 42% | 37 / 41% | 15 / 22% | 13 / 22% |

- At r256 prefill, rf2_ma_bucketed reaches 35–40%; it is the only variant that recovers the r256 prefill bandwidth.
- B3 reaches 6–28% and B4-shared 1–17%.

## Files

- `raw/multi-a100-r{64,128,256}.jsonl`: 114 MB in all, one row per (batch, implementation). Following v1's size rule, keep them out of git and on PACE scratch.
- `source/logs/`:
  - Slurm logs;
  - `env-*.txt`: versions, GPU, the tuned-table state, `rankfuse.__file__`, hashes;
  - pytest output and junit XML, and the sweep and Nsight logs.
- `source/smoke-smoke-7385227.jsonl`: the smoke mini-sweep (A100-40GB).
- `source/ncu/*.csv`: 48 Nsight CSVs; the `.ncu-rep` files were deleted after export, as in v1.
- `scripts/`:
  - `final_job.sbatch` (`MODE=smoke|sweep|ncu`);
  - `ncu_all.sh` and `ncu_multi.sh`: v1's, with this folder's paths and `rf2_ma_widths` / `rf1_ma_legacy` added;
  - `configs/`.
- `tables/`, `ALL_TABLES.md` (built by `build_tables.py`), `COMPARE.md` (built by `compare.py`).
