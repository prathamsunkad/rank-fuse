# Single-adapter kernel notes (the README before the artifact rewrite)
Triton-based kernel for efficient heterogeneous-rank MatryoshkaLoRA serving.

**Results start at [results/README.md](../results/README.md).** The final single-adapter results are
the [15 Nov A100 sweep](../results/a100_2026-11-15/SUMMARY.md) (prefill and decode, r_max 64/128/256)
and the [27 Nov mixed-batch sweep](../results/a100_2026-11-27_mixed/SUMMARY.md) (chunked-prefill steps).
How the kernels work: **[docs/ALGORITHMS.md](ALGORITHMS.md)** (written 25 Oct; its RF2 sections
predate `rf2_ranges`); the serving plan: **[docs/PLAN_MATLORA.md](PLAN_MATLORA.md)**.

### Headline (A100 80GB, one 4096 x 4096 layer, fp16, CUDA-graph GPU time)

* **`rf2_ranges` vs B1:** faster on 193 of 198 prefill/decode workloads (1.85x geomean) and 150 of
  176 mixed steps (1.64x). Every loss is at r_max 256 with most tokens at full rank.
* **RF1 vs B1** (fusion and tuning, no rank skipping): 1.5-1.8x at r_max 64 and 128, about even at
  256 (0.88-1.01x).
* **`rf2_ranges` vs RF1** (rank skipping alone): 1.09-1.26x at r_max 64 and 128, 1.75-1.91x at 256.
* All of this assumes the scheduler hands over a rank-sorted batch; plan and sort cost is measured
  separately and not in these times.

## Project framing

RankFuse makes two separate claims, and each has its own comparison:

1. **Use the nesting instead of registering every rank as an adapter.** vLLM treats each rank of a
   Matryoshka adapter as a separate adapter, with its own copy and LoRA slot (seven per adapter). One
   shared copy removes that. No mixed-rank serving implementation exists to compare against, since
   the paper's implementation only slices the matrix to the requested rank, so vLLM's approach is the
   naive baseline. Most of this win is already in the PyTorch baseline (B1), not in a custom kernel.
2. **Serve low-rank requests with less work.** RF2 reads fewer rank rows for blocks of low-rank
   tokens. This is the harder claim: it only pays off on some workloads.

### Implementations

| Implementation | What it is |
|---|---|
| **B3** (`b3_vllm`) | vLLM's kernels, with each rank as a separate padded adapter (7 copies per Matryoshka adapter) |
| **B1** (`b1_padded`) | PyTorch with one shared copy, padded to the batch's largest rank and masked; the main baseline |
| **B2** (`b2_grouped`) | PyTorch grouped by rank (the paper's slicing extended to mixed batches); loses to B1 even with grouping done ahead of time, so it is not in the final tables |
| **RF1** (`rf1_fused`) | B1's pad-and-mask math as two Triton kernels: a split-K shrink, then mask + scale + expand + add |
| **RF2** (`rf2_ranges`, main) | On a rank-sorted batch, RF1 once per rank bucket over that bucket's rows, at that bucket's width, on concurrent streams |
| `rf2_segment`, `rf2_index`, `rf2_bucketed` | Secondary RF2 variants: per-block width chosen inside the kernel (over the batch order, or through a rank-sorted index list), or per-bucket launches through index lists |

Every RF1 and RF2 variant runs the same two kernels (`rankfuse/kernels/splitk.py`); they differ only
in which tokens a block reads and how wide it runs. Split-K (splitting the long `h_in` sum across
concurrent programs) is a general Triton optimization in all of them and does not skip ranks.
Beyond one shared copy and reading a prefix of its rows, we have not found another kernel
advantage specific to the Matryoshka structure.

### Comparisons

| Comparison | What it shows |
|---|---|
| **B3 vs B1** | What using the Matryoshka structure gains over vLLM's approach |
| **RF2 vs RF1** | What rank skipping gains: the main low-rank result |
| **RF1 vs B1** | Whether RF2 is measured against a competitive kernel, not whether rank skipping helps; at r_max 256 RF1 is only about B1's speed (0.88–1.01×) |
| **RF2 vs B1** | Whether the result beats the simple approach; report it next to RF2 vs RF1 |

Quote the vLLM result with its limits: B3 is vLLM's kernels run on their own, not a vLLM server, and
RF1's gain over them on one layer (1.9–2.8×) falls to 1.1–1.3× on a whole model.

### Assumptions and future work

* **Rank-sorted batches:** `rf2_ranges` needs the scheduler to hand over requests physically sorted
  by rank; on an unsorted batch it falls back to RF1 (correct, nothing skipped). `rf2_index` needs
  only a sorted index list, the weaker assumption, and skips less. Neither has been checked against
  vLLM, and the plan/sort cost (138–218 µs per step, measured separately) is not in the kernel times.
* **CUDA graphs:** per-bucket launches change with the bucket counts, so a server needs one graph
  per bucket layout, or padding.
* **Tuning:** launch settings are tuned per (rank width, token range) on one A100 80GB PCIe
  (`rankfuse/kernels/tuned_a100.py`); other GPUs use default rules. Runs of 128 tokens or fewer have
  no tuned entry.
* **Multi-adapter serving** is a separate part of the project (`rankfuse/kernels/rankfuse_ma.py`,
  `rankfuse/baselines/multi.py`, results in `results/h200_2026-11-1*_multi_adapter/`).

### Sweep plan

How the RF2 kernels differ, the two scheduler assumptions, and why each sweep exists:
**[docs/RF2_TESTING.md](RF2_TESTING.md)**.

Report every case, including those where RF2 loses, against the ideal bound.

| Case | Workload | Config |
|---|---|---|
| **Best** | Large batches of 25–99% low ranks with the rest at r_max, down to a single request at r_max (`low_frac_100`) forcing RF1 to full width | `rf2_ideal.yaml` |
| **Average** | Sampled rank mixes, simulated serving steps, and the four chunked-prefill step types in `rf2_mixed.yaml` (decode only, one prompt filling the budget, short prompts not filling it, many partial prefills); weight results by how often each step type occurs. These mixes are assumptions, not a real trace | `rf2_realistic.yaml`, `rf2_realistic_decode.yaml`, `rf2_shapes.yaml`, `rf2_mixed.yaml` |
| **Worst** | Most tokens at full rank (`low_frac_25`/`50`, prompts at `all_max`), and small decode batches where launch cost dominates. Single-rank batches (`all_min`, `all_max`) are run as overhead checks but not reported, since they have nothing to skip | `rf2_ideal.yaml`, `rf2_mixed.yaml`, `parity.yaml`; `num_requests` in `rf2_realistic_decode.yaml` |

Change one variable at a time to isolate its effect:

| Variable | Config key |
|---|---|
| Rank mix | `dist` |
| Maximum rank | `r_max` (64, 128, 256; the paper's setting goes up to 256) |
| Batch size | `num_requests` |
| Prefill vs decode | `tokens_per_request`, `lengths` |
| Decode share of a mixed step (chunked prefill) | `lengths: chunked_<budget>_<chunk>` (fills the budget) or `serving_<k>_<budget>` (k sampled prompts, may not fill it), with `num_requests` decodes |
| Step types that are not a cross product | `grid` as a list of grids, each expanded on its own |
| Separate rank mix for prefill requests | `prefill_dist` (decodes use `dist`) |
| Total tokens | `batches` (`[num_requests, tokens_per_request]`) |
| Request order | `request_order` |

Run `parity.yaml` and `parity_add.yaml` before any other RF2 sweep.

## Layout

```
rankfuse/
  interface.py        shared contract: MatryoshkaLoRA, Batch, @register, REGISTRY
  reference.py        B0 reference (correctness oracle)
  baselines/          B1 padded+mask (padded.py), B3 vLLM's kernels (vllm_ops.py), B4 S-LoRA's CUDA
                      kernel (slora_bgmv.py, slora_ext/), and their multi-adapter versions
                      (*_multi.py); baselines/ablations/: B2 grouped and the first multi-adapter baselines
  kernels/            Triton kernels. splitk.py: the split-K engine (both kernels, check_call, launch,
                      launch settings, the multi-adapter MULTI mode and the vLLM RF1Launcher);
                      rankfuse_rf1.py: RF1 (rf1_fused); rankfuse_rf2_ranges.py: the main RF2;
                      rankfuse_rf2_index.py: the graph-safe RF2 vLLM uses; rankfuse_multi.py:
                      multi-adapter RF1-MA / RF2-MA; tuned_a100.py: per-width launch settings for one
                      A100. kernels/ablations/: comparison variants (rf2_segment, rf2_bucketed) and
                      the first multi-adapter kernels (rankfuse_ma.py)
  multi.py            multi-adapter metadata (build_meta, MultiMeta) and paged weights (PagedWeights)
  paging/             prefix paging: page pool, page managers, policy simulator
  integration/        the vLLM 0.32 plugin: single adapter, rank skipping, multi-adapter + paging

Every folder that has non-final code or results has an ablations/ subfolder with a README saying
what is in it and what replaced it.
  workloads.py        seeded shapes and rank distributions
  roofline.py         analytic bytes/FLOPs/lower-bound per strategy
tests/                correctness vs B0 for every registered impl; kernel serving features; roofline
bench/run_sweep.py    one-layer benchmark -> CSV (eager or CUDA-graph timing); bench/configs/*.yaml
bench/model_harness.py, model_forward.py   whole Qwen2.5-0.5B with each LoRA backend: check, timing
bench/vllm_step_time.py                    LoRA share of a stock vLLM step
bench/ncu_driver.py   one profiled call for Nsight Compute
analysis/plot.py      latency vs tokens, measured vs roofline
analysis/ablations/rf2_eval.py  RF2 sweep tables, including sorted vs random order
scripts/ice/          PACE ICE: env, first-run check, sweep, ncu profiling, vLLM adapter check
scripts/make_adapters.py                   random Matryoshka adapters in PEFT format
scripts/phoenix/      older PACE Phoenix scripts
```

## Local development (CPU is fine)

```bash
pip install -e ".[dev,analysis]"
pytest -q                                          # GPU-only cases are skipped
python -m rankfuse.roofline --ranks 4 8 16 32      # predicted costs per strategy
python bench/run_sweep.py bench/configs/smoke.yaml # harness check, writes results/raw/*.csv
```

## PACE ICE

Everything lives in one folder in scratch (`~/scratch/rankfuse`: this repo, the conda env, models,
adapters, caches); `scripts/ice/env.sh` sets every path and is sourced by every job.

```bash
git clone git@github.com:prathamsunkad/rank-fuse.git ~/scratch/rankfuse/rank-fuse
cd ~/scratch/rankfuse/rank-fuse
bash scripts/ice/setup_env.sh                      # once, on a login node (vLLM brings torch/triton)
sbatch scripts/ice/check.sbatch                    # GPU, versions, internet, pytest on an H200
sbatch scripts/ice/sweep.sbatch                    # tests + Llama-3.1-8B decode sweep, graph timing
sbatch --export=ALL,CONFIG=bench/configs/ablations/llama3_8b_prefill.yaml scripts/ice/sweep.sbatch
python analysis/plot.py results/raw/*.csv --out results/decode.png
```

Inside a GPU job (`salloc -p ice-gpu --gres=gpu:h200:1 -t 1:00:00 --cpus-per-task=8 --mem=64G`,
then `source scripts/ice/env.sh`):

```bash
python bench/run_sweep.py bench/configs/ablations/decode.yaml --timing graph   # GPU time only
bash scripts/ice/ncu_profile.sh rf1_fused 32 1                       # Nsight Compute, last call only
python scripts/make_adapters.py --model qwen2.5-0.5b --r-max 64 --out $RF_ADAPTERS/qwen2.5-0.5b
python bench/model_harness.py check                                  # whole model, every backend vs fp32
python bench/model_forward.py                                        # whole-model timing
python bench/vllm_step_time.py lora64 graphs results/raw/vllm_step.jsonl   # one engine per process
```

`--timing eager` (the default without the flag) includes the Python launch overhead of each call,
about 70-110 us on ICE nodes, which hides kernel differences at decode sizes; `--timing graph`
captures each call in a CUDA graph and reports GPU time only.

## Repository conventions

* **Weight layout:** `A_t [r_max, h_in]` (A transposed) and `B [r_max, h_out]`, so a rank-r prefix is
  a contiguous block of rows in both.
* **Tokens, not requests:** decode and prefill use the same flattened format, and `Batch.seg_starts`
  keeps request boundaries.
* **Per-rank scale:** `MatryoshkaLoRA.scale_per_rank` (for example α/r).
* **Correctness first:** nothing gets benchmarked until it passes `tests/test_correctness.py` against B0.

## Adding an implementation

```python
from rankfuse.interface import register, apply_scale

@register("my_kernel", requires_cuda=True)   # a new, unused name
def my_kernel(x, lora, token_ranks):   # x [T, h_in], lora.A_t [r_max, h_in], lora.B [r_max, h_out]
    ...
    return apply_scale(y, lora, token_ranks)   # y [T, h_out], LoRA delta only
```

Import the module from its package `__init__.py`. It is then tested against B0 and benchmarked automatically.
`register` also takes `dtypes=` (supported input dtypes; tests skip the others) and `prepare=`, a
function `(x, lora, token_ranks) -> kwargs` returning the per-step metadata a server would build
once (batch maximum rank, rank order, ...); passing it removes the call's host syncs, which lets
`run_sweep.py --timing graph` capture the call.
