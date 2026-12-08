# Reproducing the report's main results

One script per main result. Every script takes a mode:

* `quick`: a reduced grid (minutes to an hour). It reproduces the **trend** of the result (who wins, by
  roughly how much) and prints the paper's numbers next to its own for comparison.
* `full`: the exact configuration behind the paper's tables and figures (hours), then the same table
  builder the paper used, so the output can be compared table for table with the committed results.

```bash
bash reproduce/kernels_single.sh quick      # or: full
bash reproduce/run_all.sh quick             # every script except quality.sh, about 1.5-2 h on one GPU
```

[`EXPECTED_QUICK.md`](EXPECTED_QUICK.md) lists what each `quick` run printed for us, to compare with yours.

Output goes to `reproduce/out/<script>-<mode>/` (set `RF_REPRO_OUT` to put it elsewhere): the raw
measurements in `raw/`, the tables (`SUMMARY.md`, `TABLES.md`, ...), the commit and library versions.

## Which script reproduces which result

| Report figure / table | Claim | Script | quick | full | GPU used for the paper | Committed result to compare with |
|---|---|---|---|---|---|---|
| Single-adapter kernel speedups | Per-token rank skipping (`rf2_ranges`, `rf2_index`) beats padding (B1), vLLM's kernels (B3) and S-LoRA's kernel (B4) on Qwen2.5-7B / Llama-3.1-8B projections, r_max 64-256 | `kernels_single.sh` | ~6 min | ~7 h | A100 80GB PCIe | `results/a100_2026-11-29_single_final/TABLES.md` (T2, T4) |
| Multi-adapter kernel speedups; DRAM bytes | `rf1_ma` / `rf2_ma_splitk` beat B1 / B3 / B4, and the gap grows with the number of adapters (exception: r_max 256 prefill, where B3 often wins on `all_max` batches and the widest projection); RankFuse reads about the ideal number of bytes, vLLM's kernels 3.5-6x | `kernels_multi.sh` | ~5 min | ~7 h | A100 80GB PCIe | `results/a100_2026-11-27_multi_final/ALL_TABLES.md` |
| Standard multi-LoRA kernels | With one fixed rank per adapter (S-LoRA / Punica setting) RankFuse still beats the best baseline, most with mixed-rank pools | `kernels_standard.sh` | ~5 min | ~4 h | A100 80GB PCIe | `results/a100_2026-11-29_multi_standard/STANDARD.md` (S1) |
| Mixed batching | With prefill and decode in one step, RankFuse is never slower than vLLM's kernels, single and multi-adapter | `mixed_batching.sh` | ~10 min | ~9 h | A100 80GB PCIe | `results/a100_2026-11-23_mixed/SUMMARY.md` |
| Prefix paging: time to serve, overlap, simulation | A rank-r request is servable after ceil(r/16) pages, much sooner than the whole adapter; page copies barely slow compute; prefix paging has the best hit rate | `paging.sh` | ~2 min | ~1 h GPU + 10 min CPU | A100 80GB PCIe | `results/a100_2026-11-23_paging/tables/` |
| End-to-end, single adapter | vLLM + RankFuse serves more requests at lower latency than stock vLLM for mixed per-request ranks (0.5B, 7B) | `e2e_single.sh` | ~20 min | ~8 h | H100 (7B), H200 (0.5B) | `results/e2e_2026-11-29_icml/headline.md` |
| End-to-end, multi-adapter with prefix paging | With many Matryoshka adapters and the same adapter memory, RankFuse with paging gets several times stock vLLM's goodput (7B, 64 adapters) | `e2e_multi_paging.sh` | ~25 min | ~12 h | H100 | `results/vllm_multi_e2e_2026-11-29/TABLES.md` |
| End-to-end, standard multi-LoRA | With 500 fixed-rank adapters (S-LoRA setting), RankFuse with paging serves about 3x stock vLLM's throughput | `e2e_standard.sh` | ~20 min | ~12 h | A100-40GB | `results/e2e_multi_standard_2026-11-30/TABLES.md` |
| Accuracy vs rank | One adapter trained with the nested loss matches separately trained adapters at each rank | `quality.sh` (own environment) | ~1 h | ~20 GPU-h (pipeline in `scripts/quality/`) | L40S / H100 | quality results folder |

Quick times were measured on 8 Dec 2026 (kernel scripts on an A100 80GB PCIe or H100; e2e_single on an L40S 48GB,
e2e_standard on an A40 48GB, e2e_multi_paging on an H100), including the first vLLM start of each system; add a
few minutes on a cold cache for downloading the models and writing the synthetic adapters.

The "Report figure / table" column names each result by what it shows; the report's figure numbers
map onto these rows in the same order.

## Requirements and notes

* Install as in the top-level [README](../README.md#2-install) (or build the [Dockerfile](../Dockerfile)).
  The serving scripts need vLLM 0.32 and Hugging Face access to `Qwen/Qwen2.5-0.5B-Instruct` and
  `Qwen/Qwen2.5-7B-Instruct`; they write synthetic Matryoshka adapters on first use
  (`reproduce/out/adapters/`, or `$RF_ADAPTERS`). Timing does not depend on adapter values.
* **GPU.** Kernel results were measured on an NVIDIA A100 80GB PCIe, the GPU the launch settings
  are tuned for (`rankfuse/kernels/tuned_a100.py`). On another GPU the scripts still run, print a
  note, and should show the same trends with different absolute times.
* **Timing method** (kernels): each call is captured once in a CUDA graph and replayed, with the L2
  cache flushed before every repetition; the median over repetitions is reported, and the paper's
  tables take the median over seeds 0/1/2. Speedup = baseline time / RankFuse time on the same
  batch.
* **Serving method:** open-loop Poisson arrivals at increasing rates up to saturation, one GPU,
  every system with the same engine flags; goodput counts requests that meet TTFT <= 0.5 s and
  TPOT <= 25 or 50 ms.
* The PACE job scripts in `results/*/scripts/`, `bench/e2e/jobs/` and `scripts/ice/` are the exact
  jobs we ran; they contain our cluster paths. These reproduce scripts run the same commands
  without them.
