# ICML single-adapter end-to-end sweeps (jobs 7416033–7416036, 29–30 Nov 2026)

One adapter, with a per-request Matryoshka rank. These runs compare RankFuse against stock vLLM LoRA on
the same traces. All 4 jobs completed: no failed requests and no output-length mismatches. Every rank
check passed. Every node checked out healthy at both the start and end of its job.

Full tables:
* `headline.md`: produced by `python bench/e2e/headline.py results/e2e_2026-11-29_icml`.
* `<model>_<part>/summary.md`: every rate point, memory, and per-rank medians.
* `<model>_<part>/summary.jsonl`: raw aggregates.
* `*_rate*.jsonl`: per-request data.

## Setup

| | 0.5B (`q05_*`) | 7B (`q7_*`) |
|---|---|---|
| model | Qwen2.5-0.5B-Instruct | Qwen2.5-7B-Instruct |
| GPU | 1× H200 (A: atl1-1-03-017-16-0, B: …-017-23-0) | 1× H100 80GB HBM3 (A: atl1-1-03-013-3-0, B: …-013-13-0) |
| node check (start / end, fraction of reference) | 1.11 / 1.09, 1.16 / 1.08 | 1.10 / 1.08, 1.12 / 1.11 |
| open-loop rates (req/s) | 40 60 70 80 90 100 110 120, plus inf | 12 20 24 28 32 36 40 44 48 52, plus inf |

* **Software:** vLLM 0.32.0, torch 2.13.0+cu130, triton 3.7.1. Worktree HEAD 23499b0 plus uncommitted
  harness files (`*/commit.txt`). Job file: `bench/e2e/jobs/icml_single.sbatch`.
* **Engine:** `--max-model-len 4096 --max-num-seqs 256 --gpu-memory-utilization 0.85 --seed 0
  --no-enable-prefix-caching`, with CUDA graphs on.
* **Adapter:** synthetic r_max = 256 Matryoshka adapter on all linear layers (`adapters/synthetic_r256`).
  It is untrained, so output quality is not measured.
* **Traces:**
  * Poisson arrivals;
  * prompt lognormal (median 256, 16–2048);
  * output lognormal (median 128, 8–512), with `ignore_eos`.
* **Client:**
  * 40 s windows, at least 300 and at most 2000 requests per point;
  * stop when TTFT p50 > 1 s;
  * a warm-up grid per server (prompt {16…2000} × burst {1…64} × every rank, 72–107 s).
* **Systems:**
  * `base`: no adapter.
  * `stock-pad`: stock LoRA, with every rank tier stored as its own adapter padded to r256. This is how
    stock vLLM serves per-request ranks.
  * `stock-full`: stock LoRA, a single r256 adapter, so every request gets the full rank.
  * `stock-r8` / `stock-r64`: stock LoRA with a native r8 or r64 adapter (the fixed-rank traces only).
  * `rankfuse`: the RF1 kernel; under CUDA graphs it runs at r_limit = r_max.
  * `rankfuse-skip`: rf2_index, rank skipping under CUDA graphs.
* **Parts:**
  * B: the uniform-rank trace {8,16,32,64,128,256}, 3 trace seeds (0, 1, 2).
  * A: seed 0, with three traces:
    * skewed ranks (Zipf α = 1 over the same tiers, mostly low rank);
    * fixed rank 8;
    * fixed rank 64.

## Rank check (mean |Δ log-prob|, nats; 4 prompts × 96 tokens, teacher-forced)

| model | system | noise | adapter vs base | r8 vs r256 | r256 vs full |
|---|---|---|---|---|---|
| 0.5B | rankfuse, rankfuse-skip | 0.000 | 0.244 | 0.237 | 0.000 |
| 0.5B | stock-full / stock-pad (control) | 0.023 / 0.023 | 0.242 / 0.245 | | |
| 7B | rankfuse, rankfuse-skip | 0.000 | 0.072 | 0.072 | 0.000 |
| 7B | stock-full / stock-pad (control) | 0.021 / 0.020 | 0.071 / 0.071 | | |

The 7B "failure" seen earlier is resolved. The adapter does reach the output on 7B: both RankFuse and
stock vLLM shift the log-probs by 0.07 nats. That is too small to flip greedy tokens, so the old
greedy-text check was the wrong test, and RankFuse has no bug here.

## Headline: uniform ranks, 3 seeds (mean ± std across trace seeds)

**Column definitions:**
* **max req/s:** all 2000 requests sent at t = 0.
* **goodput:** requests/s meeting both SLOs, taking the best rate point.
* **cap:** the highest offered rate with at least 90% attainment, at grid resolution.
* **SLOs:** tight = TTFT ≤ 0.5 s and TPOT ≤ 25 ms; mid = TTFT ≤ 0.5 s and TPOT ≤ 50 ms.

### 7B, H100

| system | max req/s | goodput, tight | goodput, mid | cap, mid | TPOT p50 @ 20 req/s | TTFT p50 @ 20 req/s |
|---|---|---|---|---|---|---|
| base | 55.9 ± 1.6 | 48.2 ± 0.9 | 48.3 ± 1.0 | 52 (grid top) | 7.1 ms | 25 ms |
| **rankfuse-skip** | **39.0 ± 0.5** | **30.0 ± 0.8** | **34.5 ± 4.3** | **40.0 ± 4.0** | **11.4 ms** | **40 ms** |
| rankfuse (RF1) | 34.4 ± 0.2 | 24.4 ± 0.9 | 31.0 ± 1.0 | 34.7 ± 2.3 | 12.1 ms | 46 ms |
| stock-full | 31.7 ± 0.8 | 18.0 ± 0.5 | 27.4 ± 1.3 | 30.7 ± 6.1 | 17.6 ms | 62 ms |
| stock-pad | 27.5 ± 0.7 | 2.3 ± 0.5 | 20.7 ± 1.1 | 26.7 ± 2.3 | 31.9 ms | 101 ms |

Rank-skip vs the stock systems:

| rank-skip vs | max throughput | goodput, mid SLO | goodput, tight SLO | TPOT at 20 req/s |
|---|---|---|---|---|
| stock-pad | 1.42× | 1.67× | 13× (stock-pad never meets 25 ms TPOT) | 2.8× lower |
| stock-full | 1.23× | 1.26× | 1.67× | 1.5× lower |

Against RF1, rank skipping gives 1.13× max throughput and 1.23× tight-SLO goodput. This is the
end-to-end gain from skipping rank work under CUDA graphs at 7B.

### 0.5B, H200

| system | max req/s | goodput, tight | goodput, mid | cap, mid | TPOT p50 @ 60 req/s | TTFT p50 @ 60 req/s |
|---|---|---|---|---|---|---|
| base | 112.2 ± 2.0 | 115.6 ± 2.5 | 115.6 ± 2.5 | 120 (grid top) | 2.3 ms | 16 ms |
| **rankfuse-skip** | **99.2 ± 3.5** | **100.9 ± 3.6** | **100.9 ± 3.6** | **106.7 ± 5.8** | **3.8 ms** | **27 ms** |
| rankfuse (RF1) | 99.0 ± 2.0 | 100.0 ± 4.1 | 100.0 ± 4.1 | 106.7 ± 5.8 | 3.7 ms | 27 ms |
| stock-full | 73.6 ± 2.7 | 78.7 ± 3.6 | 78.7 ± 3.6 | 86.7 ± 5.8 | 10.9 ms | 60 ms |
| stock-pad | 66.1 ± 1.6 | 65.7 ± 3.6 | 65.7 ± 3.6 | 76.7 ± 5.8 | 12.6 ms | 74 ms |

RankFuse against the stock systems:

| RankFuse vs | max throughput | goodput | TPOT |
|---|---|---|---|
| stock-pad | 1.50× | 1.54× | 3.4× lower |
| stock-full | 1.35× | 1.28× | 2.9× lower |

At 0.5B, rank skipping matches RF1 (as on 24 Nov): LoRA FLOPs are a small share of the step there.

## Part A: other rank distributions (seed 0, single run)

| model | trace | rankfuse-skip | rankfuse | stock | skip / stock |
|---|---|---|---|---|---|
| 7B | skewed | 41.1 / 38.7 | 34.1 / 30.9 | stock-pad 26.5 / 20.9 | 1.55× / 1.85× |
| 7B | fixed r8 | 45.7 / 41.9 | 43.7 / 40.7 | stock-r8 40.5 / 38.6 | 1.13× / 1.09× |
| 7B | fixed r64 | 46.1 / 42.6 | 43.3 / 41.7 | stock-r64 39.5 / 35.3 | 1.17× / 1.21× |
| 0.5B | skewed | 99.5 / 101.7 | 98.3 / 101.4 | stock-pad 66.6 / 67.2 | 1.49× / 1.51× |
| 0.5B | fixed r8 | 102.9 / 102.6 | 99.9 / 101.7 | stock-r8 77.7 / 91.8 | 1.32× / 1.12× |
| 0.5B | fixed r64 | 102.1 / 102.4 | 100.7 / 106.6 | stock-r64 74.8 / 89.6 | 1.36× / 1.14× |

Each cell is max req/s / mid-SLO goodput.

* **Fixed rank.** RankFuse serving one r256 adapter at rank 8 or 64 beats stock vLLM serving a native r8
  or r64 adapter. So the nested-rank adapter costs no throughput against a dedicated low-rank adapter.
* **Skewed ranks** (mostly low rank) widen the 7B rank-skip gain over RF1: 1.21× max throughput, against
  1.13× on uniform ranks.
* **Base, for comparison:** 54.6 req/s on 7B and 108.8 on 0.5B, within 3% of the part B nodes. That
  makes the part A and part B numbers roughly comparable.

## Memory (from the server logs, GiB)

| model | base weights | stock-pad adapters | stock-full | RankFuse (Stage 1) | stock-r64 / r8 | KV cache, base → RankFuse |
|---|---|---|---|---|---|---|
| 7B | 14.29 | 7.26 | 1.22 | 2.52 | 0.30 / 0.04 | 50.86 → 48.09 (−5.4%) |
| 0.5B | 0.93 | 1.58 | 0.27 | 0.56 | 0.06 / 0.01 | 116.88 → 116.1 |

RankFuse Stage 1 still holds a duplicate copy of the adapter, about 2× stock-full. Removing it is
future work. It is still 2.9× smaller than stock-pad.

## Validity and caveats

* **Different GPU types.** 0.5B ran on H200 and 7B on H100, so compare across systems within a model, not
  across models. Both parts of one model ran on the same GPU type, on different nodes, with `base` as the
  cross-node reference. Every node check was at 1.08–1.16× the reference, both before and after.
* **What the seeds vary.** They vary the trace (arrivals, lengths, per-request ranks), not the server. One
  server per system replays all 3 seeds in order, so the ± is trace variance plus run-to-run noise. Part A
  is a single run.
* **Rate = inf points.** The client is always marked LAG there, because 2000 sends go out at t = 0. Their
  req/s is valid; their latencies are queueing.
* **LAG at finite rates** (client p99 lag above 50 ms) appears at 8 of 446 points. Seven are stock
  baselines at or past their capacity; the largest is 0.5B stock-pad, seed 2, 40 req/s, at 3.5 s. One is
  0.5B rankfuse fixed8 at 100 req/s (0.22 s). None changes a headline number.
* **Isolated TTFT p99 spikes of 0.4–2 s at light load** hit all systems, base included: for example
  7B rankfuse-skip s1 at 24 req/s, and base s2 at 32 and 44 req/s. So they are not specific to RankFuse.
  They show up as small dips in attainment. Their cause is unknown.
* **Censored capacity.** On 0.5B, base and a few RankFuse seeds reach the top of the grid (120 req/s), so
  their capacity is a lower bound. The goodput and max-throughput numbers are not affected.
* **Resolution of `cap`.** It is limited by the grid: 4 req/s for 7B, 10 for 0.5B. Goodput is the finer
  measure.
* **Rank-skip host overhead.** A host argsort, measured at 17–25 µs per step, is included in these
  numbers.
* **Quality.** These runs measure no quality metric; only the log-prob check above.
* **Disk.** 1.5 GB and 540 files in this folder; most of it is the per-request JSONL.
