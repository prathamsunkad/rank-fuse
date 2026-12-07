# Multi-adapter Matryoshka serving in vLLM 0.32: end to end (claim B)

Every request picks an adapter and a rank. This compares stock vLLM multi-LoRA with RankFuse,
dense and with prefix paging, under open-loop Poisson load. All tables are in `TABLES.md`, built by
`bench/e2e_multi/build_tables.py`, and the figures are `fig_*.png`.

## Setup

- **Code.** `wt/vllm-multi`, detached at `226368e`, with `rankfuse/kernels/` replaced by
  `e47a27c`'s two files: the final shared split-K kernels, identical to `e47a27c`, as checked in
  every job's `logs/provenance_*.txt`. The harness is `bench/e2e_multi/run_multi.py`, whose
  docstring defines every system and sizing rule, together with the e2e harness client, traces and
  metrics, copied unmodified.
- **Stack.** vLLM 0.32, torch 2.13, Triton 3.7.1, one GPU per job, with CUDA graphs and prefix
  caching on. Flags: `--max-model-len 4096 --max-num-seqs 256 --gpu-memory-utilization 0.85`.
- **GPU.** H100 80GB for every job except `q05_R256_N16` and seed 0 of `q05_R256_N64`, which ran on
  an H200. All systems of one configuration ran in the same job, so every comparison inside a table
  is on one GPU. The three 0.5B N=64 seeds mix H200 and H100, which adds to their ± spread.
- **Models and adapters.** Qwen2.5-7B-Instruct with r_max 128 (and 64), and Qwen2.5-0.5B-Instruct
  with r_max 256 (and 64).
  - There are N in {4, 16, 64, 256} logical adapters, all backed by one synthetic Matryoshka
    adapter. vLLM still gives each its own id, CPU-cache entry and slot or pages, and the serving
    cost does not depend on the values.
  - Within a configuration every adapter has the same r_max. Mixed r_max per adapter was checked
    only by the correctness gate.
- **Traffic.** Poisson, prompts lognormal (median 256 tokens), outputs lognormal (median 128
  tokens), forced lengths.
  - Popularity is Zipf alpha 1 (`zipf1_*`) or uniform (`uni_*`).
  - Per-request ranks are uniform over the tiers 8..r_max (`*_uniform`), skewed low with
    P(r) ∝ 1/r (`*_skewlow`), or all r_max (`*_allmax`).
  - Rates are 1-16 req/s (7B) and 8-96 req/s (0.5B). A sweep stops at saturation, with 40 s or at
    least 150 requests per point.
  - The headline configuration (7B r_max 128 N=64, and 0.5B r_max 256 N=64) has 3 trace seeds.
- **Adapter memory budget.** The rule is the same for all systems. Stock gets
  M = min(N, pow2 floor(12 GB / one r_max slot)) slots: 16 for 7B r128 (10.3 GB), 32 for 0.5B r256
  (9.0 GB).
  - The `paged-eq` pool is the same 10.3 GB. At N = 64 on 7B r128 it holds 16 of the 64 adapters at
    full rank, or more at the low ranks requests actually use.
  - `paged-small` is a quarter of the slot memory (2.7 GB on 7B: 4 full-rank adapters), so it
    evicts.
  - `paged-fit` holds all N at full rank, and is used where that is at most 24 GB. Note that on
    0.5B N=64, `paged-fit` uses 18 GB, twice stock's 9 GB.
  - Host CPU cache: at most 64 GB of adapters, which means 99 of 256 on 7B r128.
- **Systems.**
  - Stock vLLM with tier copies (`stock-tier`): one registered adapter per (adapter, rank tier),
    the only way stock vLLM can serve a requested rank.
  - Stock vLLM with everyone at r_max (`stock-full`): it ignores the rank, so it is an upper bound
    on stock throughput.
  - RankFuse dense, `rf1_ma` and `rf2_ma_splitk`, on vLLM's M slots.
  - RankFuse paged, kernel `rf1_ma`, in the fit, eq and small pools.
  - Stock's `max_loras` (M) caps how many distinct adapters one batch can hold. Paged RankFuse
    allows 64 per step, while the page budget bounds its memory.

## Headline: Qwen2.5-7B, r_max 128, N = 64, Zipf 1, ranks skewed low (H100, 3 seeds, mean ± std)

| system | max req/s | goodput@25 | goodput@50 | TPOT p50 / p99 at 4 req/s (ms) | adapter GPU GB | KV GiB |
|---|---|---|---|---|---|---|
| stock vLLM, tier copies | 4.5 ± 0.5 | 1.9 ± 0.2 | 2.7 ± 0.6 | 25.4 / 31.3 (saturated) | 10.3 | 41.1 |
| stock vLLM, all at r_max | 9.5 ± 0.5 | 3.0 ± 0.1 | 6.0 ± 0.4 | 19.8 / 27.7 | 10.3 | 41.2 |
| RankFuse dense rf1_ma | 14.4 ± 0.6 | 10.7 ± 0.3 | 10.7 ± 0.3 | 7.9 / 9.1 | 20.7 | 30.8 |
| RankFuse dense rf2_ma_splitk | 14.6 ± 0.5 | 11.3 ± 0.3 | 11.3 ± 0.3 | 7.4 / 8.5 | 20.7 | 30.8 |
| **RankFuse paged rf1, pool = stock slots (10.4 GB)** | **15.0 ± 0.9+** | **14.9 ± 1.0** | **14.9 ± 1.0** | 7.7 / 8.7 | 10.4 | 41.0 |
| RankFuse paged rf1, pool = 1/4 (2.7 GB, evicts) | 13.6 ± 0.4 | 12.3 ± 1.3 | 12.3 ± 1.3 | 7.7 / 21.5 | 2.7 | 48.2 |

goodput@X counts requests per second with TTFT <= 0.5 s and TPOT <= X ms, taking the maximum over
the rate sweep. `+` means the system still kept up at the top offered rate (16 req/s), so that
figure is a lower bound.

At the same adapter memory, paged RankFuse delivers **2.5x the goodput@50 of stock vLLM with every
request at r_max, and 5.5x stock with correct per-request ranks (tier copies)**. Its TPOT is 7.7 ms,
against 20-25 ms for stock at 4 req/s.

In paging terms, per 1000 requests the eq pool made 316 page loads (25.5 GB copied) with a
step hit rate of 0.993 and 183 cold deferrals. The small pool made 850 loads (68.6 GB), with a
hit rate of 0.979. The `zipf1_uniform` rank mix gives the same ordering: 14.4 ± 0.6 against
5.6 ± 0.3 and 2.2 ± 0.2.

## Where RankFuse wins and where it loses

- **Wins, growing with N.** Goodput@50 against stock vLLM with everyone at r_max:
  - 7B r128, Zipf skewed-low: 14.2 vs 13.8 (N=4), 14.1 vs 12.7 (N=16), 14.9 vs 6.0 (N=64);
  - 0.5B r256: 86.8 vs 77.3 (N=4), 87.0 vs 28.2 (N=64), 85.7 vs 9.2 (N=256), so 9x at N=256 with a
    pool equal to stock's slots.

  The gain comes from two things. Requests at low ranks cost low-rank time, which keeps TPOT at
  7-9 ms against 12-38 ms for stock on 7B. And the batch can mix more adapters, 64 per step against
  stock's 16 or 32 slots. Stock with tier copies, the only correct-rank stock option, is the worst
  everywhere: tiers multiply its slot churn.
- **All requests at r_max (`zipf1_allmax`).** RankFuse still wins on 7B (10.4 vs 5.6 goodput@50)
  and on 0.5B (56 vs 20), because the batch holds more adapters, not because of rank savings. Here
  the small pool collapses (2.0 on 7B and 10.1 on 0.5B): full-rank pages leave too few frames.
- **Dense vs paged.** Dense RankFuse keeps a rank-major copy of every vLLM slot, which doubles its
  adapter memory (20.7 GB, and 10 GiB less KV on 7B). Paged is better and smaller at the same
  budget. `rf2_ma_splitk` is at most about 5% ahead of `rf1_ma` (within seed noise). It gives the
  same outputs (see `gate/`).
- **Losses.**
  1. *7B N=256.* Everything lands at 3-5 req/s. The 64 GB host-cache rule holds only 99 of the 256
     r128 adapters, so all systems reload from disk: host load time is 65-88 s per 1000 requests.
     Paged RankFuse (3.7) is then below dense RankFuse (5.0), though still above stock (3.1),
     most likely because every reload also re-packs the pinned host pages (not profiled). A host-tier prefetch or cache is the gap.
  2. *Eviction-bound pools.*
     - At N = 4, the small pool (one quarter of the slots) is below stock: 7B uniform ranks 6.8 vs
       13.8; 0.5B 23.8 vs 76.8.
     - With uniform popularity on 0.5B N=64 it is also low: 24.1, though still above stock's 17.8.
     - Cold deferrals and page copies then dominate.
  3. *TTFT p99 at the lowest load (1 req/s).* RankFuse shows occasional 1-5 s outliers, where
     stock does not. These are the first requests of a sweep that touch a new adapter or kernel
     shape: page faults and Triton JIT, which the warm-up does not cover. They disappear at 2 req/s
     and above.
  4. *Near-idle small N.* With few adapters and the pool fitting everything, RankFuse matches but
     does not beat stock throughput much (14.2 vs 13.8 on 7B N=4). The win there is TPOT: 7.3 vs
     9.6 ms.

## Correctness (`gate/`, job 7416061, H100, CUDA graphs on, e47a27c kernels)

- Unit tests: 117 / 117 pass. In-engine layer check against fp32: PASS, with eviction.
- Every RankFuse engine has mean |Δ logprob| 0.039-0.040 and p99 0.22-0.23 against stock. Stock's
  own batch-composition control is 0.026 / 0.151, so RankFuse sits within the gate's 2x allowance.
  Tokens with no adapter are identical.
- The strict top-1 rule on "decisive" positions (margin >= 0.5 nats) misses 1-4 of 5,605
  positions in 6 of 8 runs. The 20-frame evicting runs pass outright. This is the same pattern as
  on the L40S (`results/vllm_multi_2026-11-24/`). It is read as noise, not a defect: stock's own
  control moves logprobs by up to 0.46 nats here. The gate's threshold was not changed.

## Caveats

- **GPU types.** H100 for all 7B runs. 0.5B N=16 and the 0.5B N=64 seed 0 ran on an H200.
  Comparisons inside one table are always on one GPU. Do not compare across these configurations
  by absolute numbers.
- **One physical adapter.** It backs all N names. Disk reads therefore hit the OS page cache, for
  every system alike, so reload costs are optimistic for all systems.
- **Stall time.** Measured on the host only: disk loads plus vLLM slot activations. Page copies are
  asynchronous on a copy stream and are not timed. "Step hit rate" is the fraction of `ensure`
  calls that issued no page copy.
- **Achieved vs offered rate.** At low load the achieved req/s is about 0.85-0.9x the offered rate,
  because the window runs from the first send to the last completion. The bias is the same for
  every system.
- **The 7B N=64 seed-0 job (7437578) hit its 4 h limit.** All of its points were written; only its
  per-request archive was lost.
- **The rate ladder tops out at 16 req/s (7B) and 96 req/s (0.5B).** `+` marks systems that had not
  saturated there.

## Files

| Folder | Job(s) | GPU |
|---|---|---|
| q05_R256_N4 | 7437570 | H100 |
| q05_R256_N16 | 7437568 | H200 |
| q05_R256_N64 (seeds 0/1/2) | 7437571 / 72 / 73 | H200 / H100 / H100 |
| q05_R256_N256 | 7437569 | H100 |
| q05_R64_N64 | 7437574 | H100 |
| q7_R128_N4 | 7437577 | H100 |
| q7_R128_N16 | 7437575 | H100 |
| q7_R128_N64 (seeds 0/1/2) | 7437578 (timeout, data complete) / 79 / 80 | H100 |
| q7_R128_N256 | 7437576 | H100 |
| q7_R64_N64 | 7437581 | H100 |

- Each run folder has:
  - `summary.jsonl`: one row per system x trace x rate x seed;
  - `stats.jsonl`: adapter traffic per point, from `rankfuse/integration/serve_stats.py`;
  - `memory.jsonl`: one row per server.
- `plans/` holds each job's grid, and `logs/provenance_*.txt` holds its commit, GPU and versions.
- `gate/` and `smoke/` hold the correctness check (7416061) and the smoke run (7416128).
- Left out of git, as in `e2e_2026-11-24`: the `raw_*.tar.gz` per-request records, the raw
  correctness dumps, and the server and Slurm logs. They stay on PACE scratch under
  `wt/vllm-multi/results/vllm_multi_e2e_2026-11-29/`.
- Rebuild the tables and figures: `python bench/e2e_multi/build_tables.py results/vllm_multi_e2e_2026-11-29`.
