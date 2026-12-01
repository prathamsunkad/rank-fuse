# Multi-adapter Matryoshka serving in vLLM 0.32: raw summaries, not yet written up

Committed on 2026-12-01 as a snapshot. Every request picks an adapter and a rank. The analysis,
tables and write-up are still to come, so treat the numbers as preliminary.

- Harness: `bench/e2e_multi/run_multi.py`. Its docstring defines the systems: base, stock-tier,
  stock-full, rf1, rf2, paged-fit, paged-eq and paged-small.
- Jobs: `scripts/ice/vllm_multi_e2e.sbatch`. `plans/` holds each job's grid (model, R, N, systems,
  traces, rates) and `logs/provenance_*.txt` holds its commit and environment.
- Per run folder: `summary.jsonl` (one row per system x trace x rate), `stats.jsonl` (adapter
  traffic) and `memory.jsonl`.

| Folder | Job(s) | GPU | State at commit |
|---|---|---|---|
| q05_R256_N4 | 7437570 | H100 | done |
| q05_R256_N16 | 7437568 | H200 | done |
| q05_R256_N64 (seeds 0/1/2) | 7437571 / 72 / 73 | H200 / H100 / H100 | done |
| q05_R256_N256 | 7437569 | H100 | done |
| q05_R64_N64 | 7437574 | H100 | done |
| q7_R128_N16 | 7437575 | H100 | done |
| q7_R128_N256 | 7437576 | H100 | done |
| q7_R128_N4, q7_R128_N64 (3 seeds), q7_R64_N64 | 7437577-81 | H100 | **running at commit time, not included** |

`gate/` and `smoke/` hold the correctness check (7416061) and the smoke run (7416128).

Left out of git, following the same rules as `e2e_2026-11-24`: the `raw_*.tar.gz` per-request
records, the raw correctness dumps (`*_graphs_*.json`) and the server and Slurm logs. They stay
on PACE scratch under `wt/vllm-multi/results/vllm_multi_e2e_2026-11-29/`.
