# Standard multi-LoRA serving (one fixed rank per adapter) in vLLM 0.32: end to end

This is an S-LoRA-style benchmark: many adapters, each with one fixed rank, and no per-request
rank. It compares stock vLLM LoRA with RankFuse multi-adapter plus prefix paging under open-loop
Poisson load. All tables are in `TABLES.md`, built by `bench/e2e_multi/build_tables.py`, and the
figures are `fig_*.png`.

## Setup

- **Code.** Same as `results/vllm_multi_e2e_2026-11-29/`: `wt/vllm-multi`, with `rankfuse/kernels/`
  identical to `e47a27c`. The harness is `bench/e2e_multi/run_standard.py`, whose docstring defines
  the systems and sizing. Engine flags, CUDA graphs and prefix caching are as in that folder.
- **GPU.** Every job ran on an **NVIDIA A100-PCIE-40GB** (`logs/provenance_*.txt`). The earlier
  snapshot note said "A100 80GB"; that was wrong.
  - On a 40 GB card, 7B leaves only about 7.5-8.4 GiB of KV cache (140-156k tokens) beside the
    10.3 GB adapter budget.
  - These numbers are therefore not comparable with the H100 Matryoshka runs or the H100 7B
    single-adapter e2e runs.
  - All systems of one configuration share a job and a GPU.
- **Models and adapters.**
  - Qwen2.5-7B-Instruct with N in {100, 500, 1000} adapters. Each adapter's rank is drawn
    uniformly from {8, 16, 32, 64} with a fixed RNG, the same for every system and seed. A variant
    adds 128 (N = 100 and 500).
  - Qwen2.5-0.5B-Instruct (N = 100 and 1000) as a quick check.
  - Each logical adapter is backed by the synthetic adapter's rank-r copy (no new files).
- **Traffic.** Poisson, popularity Zipf alpha 0.5 / 1 / 1.5, lengths as in the Matryoshka runs.
  Rates are 1-24 req/s (7B) and 8-96 req/s (0.5B), stopping at saturation. 7B N=500, alpha 1 has 3
  trace seeds; everything else has 1.
- **Systems.**
  - `stock`: stock vLLM, `max_lora_rank` = the largest rank (64, or 128 in the variant), so every
    slot is padded to it. `max_loras` = 32 slots (16 at 128), i.e. 10.3 GB, and `max_cpu_loras` =
    N, so every adapter stays in the CPU cache and is loaded at startup.
  - `paged-rf1` / `paged-rf2`: RankFuse multi with prefix paging, kernel `rf1_ma` or
    `rf2_ma_splitk`. The page pool equals stock's slot memory (128 pages of 16 rows, 10.4 GB); an
    adapter takes ceil(r/16) pages. Up to 64 distinct adapters per step, host pages for all N.
  - `fit-rf1`: a pool that holds every adapter (control, N = 100 only: 15.3 GB at ranks <= 64).

## Headline: Qwen2.5-7B, N = 500, ranks {8,16,32,64}, Zipf 1 (A100-40GB, 3 seeds, mean ± std)

| system | max req/s | goodput@25 | goodput@50 | SLO cap@50 | TPOT p50 / p99 at 2 req/s (ms) | adapter GPU GB |
|---|---|---|---|---|---|---|
| stock vLLM | 3.1 ± 0.5 | 0.5 ± 0.1 | 1.7 ± 0.1 | 2.0 ± 0.0 | 32.9 / 48.4 | 10.3 |
| RankFuse paged rf1_ma | 10.5 ± 0.2 | 5.4 ± 0.1 | 7.3 ± 1.0 | 7.3 ± 1.2 | 14.4 / 15.9 | 10.4 |
| RankFuse paged rf2_ma_splitk | 10.7 ± 0.1 | 5.5 ± 0.1 | 7.8 ± 0.8 | 9.3 ± 2.3 | 14.3 / 15.8 | 10.4 |

goodput@X counts requests per second with TTFT <= 0.5 s and TPOT <= X ms, taking the maximum over
the sweep. SLO cap@50 is the highest offered rate with at least 90% attainment.

At the same adapter memory, paged RankFuse delivers **3.4x stock's max throughput and 4.3-4.6x
its goodput@50**, at half the TPOT. Pages are unpadded (an r8 or r16 adapter takes one page and an
r64 takes four), so the pool holds about 64 adapters where stock holds 32 padded slots.

Per 1000 requests, paging made 2,840 page loads (229 GB copied) with a step hit rate of 0.87 and
1,470 cold deferrals. Stock made 1,351 slot loads with 73 s of host load time.

### Across N and alpha (goodput@50, req/s; 1 seed except the headline)

| | alpha 0.5 | alpha 1 | alpha 1.5 |
|---|---|---|---|
| N=100: stock / paged rf1 / paged rf2 / fit-rf1 | 1.6 / 8.2 / 5.7 / 7.7 | 1.8 / 8.6 / 9.0 / 6.7 | 2.8 / 8.9 / 9.1 / 8.8 |
| N=500: stock / paged rf1 / paged rf2 | 1.6 / 5.7 / 5.9 | 1.7 / 7.3 / 7.8 | 2.9 / 8.9 / 9.1 |
| N=1000: stock / paged rf1 / paged rf2 | 1.6 / 5.9 / 5.9 | 1.6 / 8.1 / 5.9 | 2.9 / 8.9 / 9.1 |

- **Ranks up to 128, alpha 1.** N=100: stock 1.3, paged rf1 6.1. N=500: stock 0.9, paged rf1 /
  rf2 5.9 / 5.9.
- **0.5B, alpha 1.** N=100: stock 17.6, paged rf1 / rf2 / fit 82.0 / 82.1 / 82.4. N=1000: stock
  6.3, paged rf1 / rf2 58.2 / 58.3.

## Where RankFuse wins and where it loses

- **Wins everywhere here, by 3-9x in goodput@50.** The advantage is larger the flatter the
  popularity (alpha 0.5) and the larger the rank spread (adding r128 pads stock's slots to 128, so
  only 16 fit). Two things explain it:
  - stock pays for padding: every slot is at the largest rank, and its TPOT is 22-41 ms against
    14-15 ms for RankFuse;
  - stock's 32-slot cap limits how many adapters a batch can mix: 1,351 slot loads per 1000
    requests at N = 500.
- **Paging traffic is heavy.** At N >= 500, the step hit rate drops to about 0.84-0.87, with about
  2,800-3,700 page loads per 1000 requests (230-300 GB copied). Cold deferrals then set the tail:
  goodput@25 stays around 5.5 req/s while max throughput reaches 10-13. More pool memory, or
  admission that favours resident adapters, is where the rest is.
- **rf1 vs rf2.** They are the same within noise: `rf2_ma_splitk` is ahead at the 3-seed headline,
  behind on some single-seed points (N=1000 alpha 1: 5.9 vs 8.1, N=100 alpha 0.5: 5.7 vs 8.2).
  Read those single-seed gaps as variance.
- **The all-resident control loses on this GPU.** `fit-rf1` at N=100 gives 6.7 vs 8.6 goodput@50
  for the 10.4 GB pool. Its 15.3 GB pool leaves only 2.96 GiB of KV (55k tokens) on a 40 GB card,
  so the KV cache, not paging, becomes the limit. On 0.5B, where memory is plentiful, all three
  RankFuse variants are equal (82 req/s).
- **Startup.** With `max_cpu_loras` = N, vLLM loads every adapter into host memory before it
  serves. For RankFuse that also packs pinned pages. A 1000-adapter 7B server takes 6.5 min
  (stock) to 13 min (paged) to start. As a result, no disk loads happen during runs.

## Caveats

- **A100-40GB with a small KV cache.** This mainly holds stock back at high concurrency: both sides
  have the same budget, but stock pads. Rerunning the headline point on an H100 or H200 would make
  it comparable with the Matryoshka results; that was asked for, but is not done.
- **One physical adapter per rank** backs all names. Weights do not affect timing.
- **Stall time is host-side only**: slot activations for stock, disk loads. Page copies are
  asynchronous and not timed. "Step hit rate" is the fraction of `ensure` calls that issued no
  page copy.
- **Stock's `max_loras` (32)** follows the shared 12 GB slot-budget rule. Paged RankFuse allows up
  to 64 distinct adapters per step from the same memory. That difference is part of what is
  measured.
- **Achieved req/s is about 0.85-0.9x the offered rate at low load** (a window effect, the same for
  all systems).

## Files

| Folder | Job | Setup |
|---|---|---|
| q7_N100_r8-16-32-64 | 7440032 | Qwen2.5-7B, 100 adapters, ranks {8,16,32,64}, alpha 0.5/1/1.5 |
| q7_N500_r8-16-32-64 | 7440031 | 500 adapters, alpha 0.5/1/1.5, plus seeds 1 and 2 at alpha 1 |
| q7_N1000_r8-16-32-64 | 7440033 | 1000 adapters |
| q7_N500_r8-16-32-64-128, q7_N100_r8-16-32-64-128 | 7440034 | ranks up to 128, alpha 1 |
| q05_N100 / q05_N1000 | 7440035 | Qwen2.5-0.5B check, alpha 1 |
| smoke/ | 7437609 | smoke test |

All of these ran on an A100-PCIE-40GB.

- Each folder holds `summary.jsonl`, `stats.jsonl` and `memory.jsonl` (as in the Matryoshka folder).
- `plans/` holds each job's grid, and `logs/provenance_*.txt` holds its commit, GPU and versions.
- Left out of git: the `raw_*.tar.gz` per-request records and the Slurm logs. They stay on PACE
  scratch under `wt/vllm-multi/results/e2e_multi_standard_2026-11-30/`.
- Rebuild the tables and figures: `python bench/e2e_multi/build_tables.py results/e2e_multi_standard_2026-11-30`.
