# Mixed (chunked-prefill) steps, single adapter, A100 80GB PCIe, 27 Nov 2026

Serving steps where running decodes and prompt (or prompt-chunk) tokens share one batch, as with
vLLM's chunked prefill. Same environment as the final curated results (`../a100_2026-11-15/`):
Phoenix, NVIDIA A100 80GB PCIe, torch 2.14.1+cu130, Triton 3.8.0, the loop-expand tuned table.

* **Job 16236154** (inferno, `gts-smussmann3-paid`, node atl1-1-01-002-16-0), commit 8264f8f,
  `bench/configs/rf2_mixed.yaml`. 1 h 01 min, exit 0, no graph-capture fallbacks.
* **Tests first:** 2356 passed, 5 skipped (vLLM). `tests/test_multi_adapter.py` was ignored
  (`PYTEST_ADDOPTS=--ignore=...`): it imports `bgmv_forward`, which `main` lacks (fix on
  `fix/restore-bgmv-forward`). An earlier submission (16184888) failed on that import before timing.
* Settings: 4096 × 4096 fp16, add mode, CUDA-graph timing, L2 flushed, 30 reps × 20 replays, 3 seeds.
  Each workload's time is the median over seeds of each seed's median. Run-to-run noise
  (`rf1_fused` pass 1 / pass 0): median 1.000, p10–p90 0.996–1.005.
* Raw CSV (not in git): `results/raw/rf2_mixed-NVIDIA_A100_80GB_PCIe-20261127-145906.csv`.
  Per-workload medians: `raw_medians.csv`. Every table: `tables.txt`, from
  `python results/a100_2026-11-27_mixed/build_summary.py <raw csv> [--ice ...] --medians raw_medians.csv`.

Speedup = B1 time / kernel time on the same batch; geomean over workloads; win = more than 2%
faster, loss = more than 2% slower. These steps are synthetic (no trace behind the mix of step
types), so results are reported per step type and not weighted.

## Workloads

176 workloads × 6 kernels (`rf1_fused`, `rf2_segment`, `rf2_index`, `rf2_ranges`,
`rf2_bucketed_tuned`, `b1_padded`), 6336 rows. r_max 128 and 256; 32 or 256 decodes; decode rank
mix `skew_low` or `zipf_1`; request order random or sorted. Prompts take their ranks from the same
mix as the decodes, from `skew_high`, or all at r_max (`prefill_dist`).

| Step type | `lengths` | What it is | Decode share of tokens |
|---|---|---|---|
| Decode only | – | No prompt waiting | 100% |
| One prompt fills | `chunked_2048_2048`, `chunked_8192_8192` | One prompt chunk takes the leftover budget (vLLM's default) | 0.4–12.5% |
| Short prompts | `serving_1_2048`, `serving_2_8192` | 1–2 sampled prompts (log-normal, median 256) that do not fill the budget | 3.5–83% |
| Partial prefills | `chunked_2048_512`, `chunked_8192_512`, `chunked_8192_2048` | Several prompt chunks capped at 512 or 2048 tokens | 0.4–12.5% |

Budgets 2048 (vLLM's online default) and 8192 (offline default).

## Headline: `rf2_ranges` on sorted rows vs B1

Wins 150 of 176, 1.64× geomean, worst 0.76×.

| Step type | Budget | r_max 128 | r_max 256 |
|---|---|---|---|
| Decode only | – | 1.66× (4/4) | 1.48× (4/4) |
| One prompt fills | 2048 | 1.78× (12/12) | 1.47× (8/12) |
| One prompt fills | 8192 | 1.94× (12/12) | 1.69× (8/12) |
| Short prompts | 2048 | 1.77× (12/12) | 1.47× (10/12) |
| Short prompts | 8192 | 1.74× (12/12) | 1.34× (8/12) |
| Partial prefills | 2048 | 1.81× (12/12) | 1.33× (8/12) |
| Partial prefills | 8192 | 1.96× (24/24) | 1.47× (16/24) |

At r_max 128 it never loses. All 24 losses are at r_max 256 with every prompt at full rank:

| Prompt ranks | r_max 128 | r_max 256 |
|---|---|---|
| Same mix as the decodes (includes decode-only) | 2.02× (32/32) | 1.98× (32/32) |
| `skew_high` | 1.88× (28/28) | 1.63× (28/28) |
| All at r_max | 1.62× (28/28) | **0.92× (2/28 wins, worst 0.76×)** |

With every prompt token at r_max 256, most of the step is at full width, so there is little to
skip, and RF1 at full width is itself about B1's speed (0.88× here). The decode count barely
matters: 1.45× with 32 decodes, 1.47× with 256 at r_max 256.

## Every kernel vs B1

Each kernel on the order its scheduler assumption needs: sorted for `rf2_ranges` / `rf2_segment`,
random for the others.

| Kernel | Order | All workloads | Wins / losses | r_max 128 | r_max 256, mixed step types |
|---|---|---|---|---|---|
| **`rf2_ranges`** | sorted | **1.64×** | 150 / 24 | 1.66–1.96×, no losses | 1.33–1.69× |
| `rf2_bucketed_tuned` | random | 1.41× | 137 / 27 | 1.51–1.90×, no losses | 0.94–1.41× |
| `rf2_segment` | sorted | 1.30× | 138 / 28 | 1.51–1.80×, no losses | 0.96–1.12× |
| `rf2_index` | random | 1.27× | 128 / 33 | 1.49–1.77×, no losses | 0.92–1.09× |
| `rf1_fused` | random | 1.24× | 109 / 67 | 1.39–1.80×, no losses | 0.81–1.05× |

At r_max 256 decode-only steps every kernel beats B1 (1.23–1.48×).

**`rf2_ranges` vs RF1** (both sorted): 1.33× overall, 126 wins, 4 losses. At r_max 256 it is
1.20× on decode-only and 1.46–1.70× on mixed steps. At r_max 128 decode-only it is 0.93× (2 of 4
lost): every token is narrow and per-bucket launches cost more than the rank they skip. On mixed
steps at r_max 128 it is 1.13–1.25×.

**Unsorted rows at r_max 256:** RF1 loses on most mixed steps (0.81–1.05×, 67 of 84 lost), and
`rf2_index` breaks even (0.92–1.09×). Rank skipping on random order recovers only part of the gap;
the full gain needs the sorted batch.

## Against the curated workloads

The mixed steps are different workloads from `rf2_ideal` / `rf2_skew`, so this is not a
one-to-one comparison. The picture is the same: `rf2_ranges` wins nearly everywhere and loses only
at r_max 256 when most tokens are at full width (curated: 193/198, 1.85×; mixed: 150/176, 1.64×).
Mixed steps sit a little lower because a prompt's tokens all share one rank, so a prompt at a high
rank fills many blocks at full width.

## Cross-check: Pratham's ICE run of the same grid

Pratham ran the same grid on ICE A100 80GB PCIe nodes (23–24 Nov, torch 2.13, Triton 3.7.1;
`results/a100_2026-11-23_mixed/` on `pratham/newmultiadapter`, which also adds r_max 64, B3, B4 and a
multi-adapter part). On the 352 shared workload × order rows, his times / ours:

| Kernel | ICE / Phoenix, geomean | p10–p90 |
|---|---|---|
| `b1_padded` | 1.000 | 0.994–1.007 |
| `rf1_fused` | 1.008 | 0.997–1.023 |
| `rf2_ranges` | 1.003 | 0.988–1.022 |
| `rf2_index` | 1.004 | 0.988–1.022 |
| `rf2_bucketed_tuned` | 1.004 | 0.985–1.022 |
| `rf2_segment` | 1.008 | 0.991–1.028 |

`rf2_ranges` vs B1 is 1.64× on both, with the same win / tie / loss call on all 176 workloads;
RF1 vs B1 1.24× / 1.23× (176 of 176 agree); `rf2_index` vs B1 1.27× on both (164 of 176 agree, the
rest within the 2% band). The cluster and the torch / Triton versions do not change these results,
so his r_max 64 and baseline (B3, B4) numbers can be reported next to these.

## Caveats

* Single adapter only. Multi-adapter mixed steps are in Pratham's run only.
* Host time to build each kernel's plan is not counted. The sweep's `prepare_us` is one cold call
  per workload (first-call overhead included), so it is not used here; Pratham's dedicated
  measurement (`bench/mixed_prepare_cost.py` on his branch) gives `rf2_ranges` plan + sort
  138–218 µs, `rf2_index` 100–120 µs, B1 ~37 µs per step, about 0.06× at most once spread over a
  7B model's 196 LoRA calls.
* Per-bucket launches need one CUDA graph per bucket layout, as in the curated results.
* `rf2_ranges` assumes the scheduler hands it a rank-sorted batch. Pratham's run also times
  permuting rows on every call (`rf2_ranges+permute`), which loses to B1 at r_max 64.
* Step-type frequencies are not known, so no single weighted "serving" number is given.
