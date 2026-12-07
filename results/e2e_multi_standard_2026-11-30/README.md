# Standard multi-LoRA serving (one fixed rank per adapter) in vLLM 0.32: raw summaries, not yet written up

Committed on 2026-12-01 as a snapshot. All jobs finished, on an A100 80GB. The analysis, tables
and write-up are still to come, so treat the numbers as preliminary.

- Harness: `bench/e2e_multi/run_standard.py`. Its docstring defines the systems:
    - `stock`: vLLM with every slot padded to the pool's max rank;
    - `paged-rf1` / `paged-rf2`: RankFuse plus prefix paging, with a pool equal to stock's slot memory;
    - `fit-rf1`: a pool that holds every adapter.
- Traces: adapter popularity is Zipf with alpha 0.5, 1 or 1.5.
- Jobs: `scripts/ice/vllm_multi_std.sbatch`, with grids in `plans/` and provenance in `logs/`.

| Folder | Job | Setup |
|---|---|---|
| q7_N100_r8-16-32-64 | 7440032 | Qwen2.5-7B, 100 adapters, ranks {8,16,32,64} |
| q7_N500_r8-16-32-64 | 7440031 | 500 adapters, 3 seeds at alpha 1 |
| q7_N1000_r8-16-32-64 | 7440033 | 1000 adapters |
| q7_N500_r8-16-32-64-128, q7_N100_r8-16-32-64-128 | 7440034 | ranks up to 128 |
| q05_N100 / q05_N1000 | 7440035 | Qwen2.5-0.5B check |
| smoke/ | 7437609 | smoke test |

Left out of git: the `raw_*.tar.gz` per-request records and the logs. They stay on PACE scratch
under `wt/vllm-multi/results/e2e_multi_standard_2026-11-30/`.
