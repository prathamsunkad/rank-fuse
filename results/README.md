# RankFuse results

Start here. This folder holds the latest run of each experiment, plus earlier runs that those runs
still cite. Superseded and ablation-only runs are in [ablations/](ablations/README.md).

Code names in older folders: `rf1_fused` was in `rankfuse/kernels/rankfuse_fused.py` and now lives in
`rankfuse_rf1.py` on top of `splitk.py` (the multi-adapter MULTI mode and the vLLM RF1Launcher are in
`splitk.py` too). `rf2_splitk`, `rf1_single`, `rf2_fused`, `rf1_masked`, `rf2_ragged` and the
self-graphing B1g / B2g baselines have since been removed.

**Final results (used in the report)**

| Folder | Experiment |
|---|---|
| [a100_2026-11-29_single_final/](a100_2026-11-29_single_final/README.md) | Single-adapter kernels on the final code: reproduces 15 Nov, tuned table on/off, Qwen2.5-7B / Llama-3.1-8B shapes vs B1 / B3 / B4 |
| [a100_2026-11-15/](a100_2026-11-15/SUMMARY.md) | Single-adapter kernels: RF1 / RF2 (`rf2_ranges`) vs B1, by r_max (the reference run the rerun reproduces) |
| [a100_2026-11-27_multi_final/](a100_2026-11-27_multi_final/README.md) | Multi-adapter kernels on the final code (`rf1_ma`, `rf2_ma_splitk`) vs B1 / B3 / B4, r_max 64/128/256, Nsight bytes |
| [a100_2026-11-29_multi_standard/](a100_2026-11-29_multi_standard/README.md) | Standard multi-LoRA benchmark (S-LoRA / Punica style: one fixed rank per adapter) |
| [a100_2026-11-23_mixed/](a100_2026-11-23_mixed/README.md) | Mixed batching (chunked prefill), single and multi adapter |
| [a100_2026-11-27_mixed/](a100_2026-11-27_mixed/SUMMARY.md) | Mixed steps, single adapter: Tony's run of `rf2_mixed.yaml`, cross-checked against the ICE run |
| [a100_2026-11-23_paging/](a100_2026-11-23_paging/README.md) | Prefix paging: copy timings and residency-policy simulation |
| [vllm_multi_2026-11-24/](vllm_multi_2026-11-24/) | Multi-adapter + paging inside vLLM 0.32: correctness, rank vs GPU time |
| [e2e_2026-11-29_icml/](e2e_2026-11-29_icml/README.md) | End-to-end vLLM serving, single adapter, 0.5B and 7B, 3 trace seeds |
| [vllm_multi_e2e_2026-11-29/](vllm_multi_e2e_2026-11-29/README.md) | End-to-end vLLM serving, multi-adapter Matryoshka with prefix paging |
| [e2e_multi_standard_2026-11-30/](e2e_multi_standard_2026-11-30/README.md) | End-to-end vLLM serving, standard multi-LoRA (fixed rank per adapter) |
| [quality_2026-11-24/](quality_2026-11-24/) | Quality vs rank, Matryoshka training (scripts and manifests; the 27 Nov figures are on PACE scratch) |

**Supporting runs (cited by the final ones)**

| Folder | Experiment |
|---|---|
| [a100_2026-11-23_multi_v1/](a100_2026-11-23_multi_v1/README.md) | Multi-adapter kernels on the Stage 2 code (`rf1_ma_legacy`); superseded by `multi_final` |
| [e2e_2026-11-24/](e2e_2026-11-24/README.md) | First end-to-end runs; superseded by `e2e_2026-11-29_icml` |
| [e2e_2026-11-24_rankskip_l40s/](e2e_2026-11-24_rankskip_l40s/README.md) | Rank skipping under CUDA graphs (`rf2_index`): correctness and break-even, L40S |
| [e2e_2026-11-24_smoke_l40s/](e2e_2026-11-24_smoke_l40s/) | E2E smoke run and server memory |
| [h200_2026-11-03_vllm/](h200_2026-11-03_vllm/README.md) | Stage 1 inside vLLM: fast launch path, correctness gate vs stock, step time |
| [a100_2026-11-06/](a100_2026-11-06/SUMMARY.md) | Kernels after the first tuning; `a100_2026-11-15/COMPARE_NOV06.md` compares against it |
| [h200_2026-11-03_multi/](h200_2026-11-03_multi/README.md) | Multi-adapter kernels on H200; `a100_2026-11-23_multi_v1` reads its raw data (table 11) |
| [RF1_HISTORY.md](RF1_HISTORY.md), [RF2_HISTORY.md](RF2_HISTORY.md) | How RF1 and RF2 got to the final designs |
| [ablations/](ablations/README.md) | Superseded runs: October H200/A100 sweeps, 5 Nov RF2 study, B4 on H200, the old multi-adapter kernels, slide tables |
| `raw/` | Raw sweep CSVs (not in git) |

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

## Mixed (chunked-prefill) steps (27 Nov)

* `rf2_ranges` beats B1 in 150 of 176 mixed decode + prefill steps, 1.64× geomean: 1.66–1.96× by
  step type at r_max 128 (no losses), 1.33–1.69× at 256. All 24 losses are at r_max 256 with every
  prompt at full rank (0.92× there); with prompts on the decodes' mix it is 1.98×.
* On unsorted rows at r_max 256, RF1 loses most mixed steps to B1 and `rf2_index` breaks even.
* Pratham's ICE run of the same grid matches within 1% per kernel, with the same win / loss call
  for `rf2_ranges` on every workload.
