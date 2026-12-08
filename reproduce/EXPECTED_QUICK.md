# What `quick` mode printed for us

What each `reproduce/<script>.sh quick` run printed when we ran it on 8 Dec 2026, from `main`. Use it to check
your own run. Quick mode uses a reduced grid (fewer shapes, one trace seed, the 0.5B model for serving), so it
should reproduce the **trends** of the paper's results (who wins, roughly by how much), not the paper's exact
numbers. The paper's numbers come from `full` mode and are in the committed results each row links to.

Speedup = baseline time / RankFuse time on the same batch (> 1: RankFuse faster). "x/y slower" counts the
batches where RankFuse was slower than that baseline. Times are the script's own run time on one GPU, after
the Python environment is installed; the first serving run also downloads the models.

| Script | GPU we used | Time | Result |
|---|---|---|---|
| `kernels_single.sh` | A100 80GB PCIe | 6 min | pass |
| `kernels_multi.sh` | A100 80GB PCIe; again on an H200 | 3.5 min; 5.5 min | pass |
| `kernels_standard.sh` | H100 80GB | 3.5 min | pass |
| `mixed_batching.sh` | A100 80GB PCIe | 9 min | pass |
| `paging.sh` | A100 80GB PCIe | 1 min | pass |
| `e2e_single.sh` | L40S 48GB | 17.5 min | pass (exit 0, no failed runs) |
| `e2e_multi_paging.sh` | H100 80GB | 21 min | pass (exit 0, no failed runs) |
| `e2e_standard.sh` | A40 48GB | 17 min | pass (exit 0, no failed runs) |
| `examples/01`-`03` | A100 80GB PCIe | 42 s, 11 s, 5 s | pass |
| `examples/04_vllm_serving.sh` | H100 80GB | 10 min (cold cache) | pass |

## Kernels

**`kernels_single.sh`** (A100 80GB PCIe): `rf2_ranges` vs B1 / B3 / B4, geometric mean over the quick grid.

| r_max | decode | prefill |
|---|---|---|
| 64 | 1.92x / 2.13x / 3.08x | 1.74x / 1.75x / 18.9x |
| 128 | 1.63x / 2.32x / 3.67x | 1.68x / 2.49x / 34.1x |
| 256 | 1.26x / 2.48x / 4.15x | 1.35x / 3.37x / 52.9x |

At r_max 256, `rf2_ranges` is slower than B1 in 14/72 decode and 8/24 prefill batches, mostly `all_max`
batches (every request at r_max, so there is no rank to skip). With mixed ranks it is slower than B1 in 1 of
16 batches and never slower than B3. Paper (full mode): vs B1 1.45-1.96x decode, 1.74-1.85x prefill; vs B3
2.1-5.1x.

**`kernels_multi.sh`** (A100 80GB PCIe): `rf2_ma_splitk` vs B3 (vLLM's kernels), geometric mean, N = number
of adapters in the batch.

| r_max | decode, N = 1 / 16 / 64 | prefill, N = 1 / 16 / 64 |
|---|---|---|
| 64 | 1.68x / 2.96x / 3.11x | 1.50x / 1.62x / 1.71x |
| 128 | 1.81x / 3.30x / 3.47x | 1.43x / 1.60x / 1.64x |
| 256 | 1.91x / 3.60x / 3.85x | 0.96x / 1.07x / 1.13x |

vs B1: 2.3-9.9x at r_max 64, 1.4-5.2x at r_max 256; vs B4 (copies): about 16-26x in prefill. The gap over B3
grows with the number of adapters, as in the paper.

r_max 256 prefill is the one regime where RankFuse is often not faster than B3 (4-5 of 9 batches per N).
By rank mix (27 batches, both GPUs agree):

| rank mix | `rf2_ma_splitk` vs B3, A100 | H200 |
|---|---|---|
| all_max | 0.66x (9/9 slower) | 0.74x (8/9) |
| uniform | 1.17x (3/9 slower) | 1.25x (3/9) |
| skew_low | 1.51x (2/9 slower) | 1.55x (0/9) |

The losses are `all_max` batches, plus the wide `gate_up` projection of Qwen2.5-7B (3,584 -> 37,888) with
mixed ranks (0.71-0.82x with uniform ranks). On the other two shapes, mixed-rank batches are 1.29-2.00x faster
than B3. The quick grid has only 3 shapes, one of them this wide one, so its r_max 256 prefill means are lower
than the paper's (2.42x geometric mean over 1,620 batches, 200 slower; see
`results/a100_2026-11-27_multi_final/README.md`).

**`kernels_standard.sh`** (H100 80GB): one fixed rank per adapter (S-LoRA / Punica setting), `rf2_ma_splitk`
vs B3: mixed rank pool (8-128) 2.20x decode, 1.85x prefill, never slower; all adapters at rank 8 1.79x /
1.78x; all at rank 128 1.52x / 1.31x. vs B1: 3.5-7.5x. Paper: 1.05-1.51x decode, 1.33-2.72x prefill vs the
best baseline per batch, largest with mixed pools.

**`mixed_batching.sh`** (A100 80GB PCIe): prefill and decode in one step. Multi-adapter `rf1_ma` /
`rf2_ma_splitk` vs B3: about 2.7-6.5x, never slower. Single adapter: never slower than B3; at r_max 256 with
Zipf ranks, `rf2_ranges` is slower than B1 in 7/15 batches (worst 0.85x), as the paper reports for r_max 256.

**`paging.sh`** (A100 80GB PCIe): fitted copy cost 26.29 GB/s and 2.05 us per call (paper: 26.28 / 2.04).
Time until a cold request can run:

| model | request rank | its pages loaded | whole adapter loaded | sooner by |
|---|---|---|---|---|
| Qwen2.5-7B | 16 | 3.14 ms | 49.42 ms | 15.8x |
| Qwen2.5-7B | 64 | 12.4 ms | 49.4 ms | 4.0x |
| Qwen2.5-0.5B | 16 | 1.63 ms | 22.25 ms | 13.6x |

Paper: 3.1 vs 49.4 ms (15.8x) for 7B at rank 16.

## End-to-end serving (Qwen2.5-0.5B, one trace seed)

**`e2e_single.sh`** (L40S 48GB): one Matryoshka adapter, uniform per-request ranks 8-256. Maximum throughput
(requests/s at an unbounded arrival rate): base model 106.7, RankFuse with rank skipping 78.2, RankFuse 71.7,
stock vLLM at r_max 57.1, stock vLLM with per-rank padded copies 47.4, so 1.37x and 1.65x over stock. Goodput at
TPOT <= 25 ms: 62.1 vs 53.8 and 37.5 req/s. The light-load latency columns print `n/a` (quick mode has no run at
that rate). Paper (H100, 7B, 3 seeds): 39.0 vs 31.7 and 27.5 req/s (1.23x / 1.42x).

**`e2e_multi_paging.sh`** (H100 80GB): 16 Matryoshka adapters, r_max 64, Zipf adapter popularity. Maximum
throughput: RankFuse (`rf1_ma` and `rf2_ma_splitk`) 101.6 req/s vs stock vLLM at r_max 69.3 and stock with
per-rank copies 42.4 (1.47x / 2.40x). With paging and a pool that holds every adapter 97.1; with a quarter-size
pool 47.0 (843 evictions). Goodput at TPOT <= 50 ms: 87.1 vs 59.2 and 32.2. Paper (H100, 7B, 64 adapters,
r_max 128): goodput 14.9 vs 6.0 and 2.7 req/s.

**`e2e_standard.sh`** (A40 48GB): 100 adapters with fixed ranks 8-64, Zipf 1. RankFuse with paging served at
least 23.7 req/s vs at least 13.5 for stock vLLM (the rate ladder stops at 32 req/s); goodput at TPOT <= 25 ms
23.7 vs 5.3; highest rate meeting the 50 ms target 32 vs 8 req/s. Paper (A100-40GB, 7B, 500 adapters): 10.7 vs
3.1 req/s throughput, goodput 7.8 vs 1.7.

## If your run differs

* Different GPU: the kernel launch settings are tuned for the A100 80GB PCIe; other GPUs should show the same
  winners with different microseconds (our H200 rerun of `kernels_multi.sh` matched the A100 trends above).
* An e2e script exits 1 and prints `FAILED: ...`: a server did not start. Its log is named on that line; the
  usual causes are another process holding GPU memory or no Hugging Face access to the model.
