# RankFuse: serving Matryoshka LoRA adapters at per-request rank

A **Matryoshka (nested-rank) LoRA adapter** contains every lower rank inside it: rank r is the first
r rows of `A_t [r_max, h_in]` and `B [r_max, h_out]`. That makes rank a per-request knob, but
today's serving systems cannot use it: vLLM pads every adapter slot to `max_lora_rank`, and
vLLM and S-LoRA load adapters whole. RankFuse makes per-request rank cheap:

* **Rank-skipping LoRA kernels** (Triton): each token pays only for its own rank, in one adapter
  or across many adapters in one batch, and the skipping still works inside CUDA graphs.
* **Prefix paging**: adapters are loaded in pages of 16 rank rows across the whole model, so a
  rank-r request can run as soon as ceil(r/16) pages are on the GPU.
* **A vLLM 0.32 plugin**: requests choose an adapter and a rank over HTTP
  (`"vllm_xargs": {"matryoshka_rank": r}`), served by the kernels and the page manager above.

This README is the artifact guide: requirements, a short getting-started path, and how to
reproduce each result in the report. Ready-to-run demos are in [`examples/`](examples/README.md).
Every result folder is listed in [`results/README.md`](results/README.md).

---

## 1. Requirements

| | Needed for | Tested with |
|---|---|---|
| Linux, NVIDIA GPU, compute capability 8.0+ (A100, H100, H200, L40S) | everything except the CPU-only tests | PACE ICE (Georgia Tech) |
| **A100 80GB PCIe** | reproducing the kernel numbers exactly: the launch settings are tuned for this GPU (`rankfuse/kernels/tuned_a100.py`); other GPUs use default rules and are correct but somewhat slower | kernel sweeps |
| H100 80GB / H200 | end-to-end serving | serving runs |
| Python 3.11, PyTorch 2.13 (CUDA 13), Triton 3.7.1, vLLM 0.32.0 | full pinned list: [`requirements-lock.txt`](requirements-lock.txt) | |
| `nvcc` matching torch's CUDA major version | B4, the S-LoRA CUDA baseline (JIT-built on first use; the pip-installed CUDA toolkit is found automatically) | |
| Hugging Face access to `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-7B-Instruct` | serving runs and example 4 | |

## 2. Install

```bash
git clone <this repository> rank-fuse && cd rank-fuse
conda create -y -n rankfuse python=3.11 && conda activate rankfuse
pip install vllm==0.32.0             # brings PyTorch 2.13 and Triton 3.7.1
pip install -e ".[analysis,dev]"     # this package, matplotlib, pytest
# exact versions, if needed:  pip install -r requirements-lock.txt
```

Alternatives: `conda env create -f environment.yml`, or the container in [`Dockerfile`](Dockerfile),
most easily through [`docker-compose.yml`](docker-compose.yml) (needs the NVIDIA Container Toolkit):

```bash
docker compose build
docker compose run --rm rankfuse python examples/01_single_adapter_kernels.py
docker compose run --rm rankfuse bash reproduce/kernels_single.sh quick
```

Without Compose: `docker build -t rankfuse . && docker run --gpus all --ipc=host -it rankfuse`. The
container was written from the pinned versions we ran with; our results were produced without it.
The quality-vs-rank study uses
its own environment (`scripts/quality/requirements-quality.txt`).

The package also installs a vLLM plugin entry point (`vllm.general_plugins`); it does nothing
unless `RANKFUSE_VLLM=1` is set.

On PACE ICE, `bash scripts/ice/setup_env.sh` does the above in `~/scratch/rankfuse`, and every job
sources `scripts/ice/env.sh` for the paths.

## 3. Getting started (about 30 minutes, one GPU)

```bash
pytest -q tests/test_correctness.py tests/test_multi_correctness.py     # every kernel vs the fp32 reference
python examples/01_single_adapter_kernels.py    # one adapter, per-token ranks: RF1 / RF2 vs B1 / B3
python examples/02_multi_adapter_kernels.py     # many adapters: rf1_ma / rf2_ma_splitk vs B1 / B3
python examples/03_prefix_paging.py             # load rank pages on demand; kernel reads the paged pool
bash examples/04_vllm_serving.sh                # vLLM + RankFuse: adapter and rank per HTTP request
```

Each example prints a correctness check (`ok` = matches the fp32 reference) and CUDA-graph GPU
times; see [`examples/README.md`](examples/README.md) for what to expect. `pytest -q` runs the
whole suite (about 18,000 cases; GPU-only cases are skipped on a CPU machine; about 15 minutes on
an H100).

---

## 4. Reproducing the report's results

**Start with [`reproduce/`](reproduce/README.md):** one script per main result, each with a `quick`
mode (a reduced grid that shows the trend, minutes) and a `full` mode (the exact paper configuration,
hours), e.g. `bash reproduce/kernels_multi.sh quick`; `bash reproduce/run_all.sh quick` runs them all.
Its README maps every script to the figure or table it reproduces. The rest of this section
describes the underlying commands.

Every kernel number is GPU time from **CUDA-graph replay** (each call captured once, replayed 20
times per repetition, L2 cache flushed before each repetition, median over repetitions and over
seeds 0/1/2). Kernel-level numbers time **one LoRA layer** (`y += x A_t[:r]^T B[:r]`); serving
numbers time the whole vLLM server.

Each experiment's folder in `results/` has a README with the exact conditions, the jobs we ran,
the tables, and the command that rebuilds the tables from the raw data. Raw per-batch data larger
than about 5 MB is not in git (the READMEs say so).

| # | Claim in the report | Result folder | Run | Build tables | GPU, time |
|---|---|---|---|---|---|
| 1 | **Single-adapter kernels**: `rf2_ranges` vs padding (B1), vLLM's kernels (B3), S-LoRA's kernel (B4) on Qwen2.5-7B / Llama-3.1-8B shapes, r_max 64/128/256; Tony's 15 Nov results reproduce | [`a100_2026-11-29_single_final`](results/a100_2026-11-29_single_final/README.md) | `python bench/run_sweep.py <cfg>` for `rf2_ideal_bound`, `rf2_ideal`, `rf2_skew`; `python bench/run_mixed_sweep.py <cfg>` for `single_shapes_r{64,128,256}` (configs in the folder's `scripts/configs/`) | `python results/a100_2026-11-29_single_final/build_single.py` | A100 80GB, ~6 h |
| 2 | **Multi-adapter kernels** (`rf1_ma`, `rf2_ma_splitk`) vs B1 / B3 / B4 with 1-256 adapters; Nsight DRAM bytes vs ideal | [`a100_2026-11-27_multi_final`](results/a100_2026-11-27_multi_final/README.md) | `python bench/run_multi_sweep.py results/a100_2026-11-27_multi_final/scripts/configs/multi_a100_final_r{64,128,256}.yaml --out <raw>.jsonl`; Nsight: `scripts/ncu_all.sh` in the folder | `python build_tables.py && python compare.py` (in the folder) | A100 80GB, ~6 h + 20 min |
| 3 | **Standard multi-LoRA** (S-LoRA / Punica setting: one fixed rank per adapter) | [`a100_2026-11-29_multi_standard`](results/a100_2026-11-29_multi_standard/README.md) | `python results/a100_2026-11-29_multi_standard/scripts/run_standard_sweep.py <cfg> --out <raw>.jsonl` | `build_standard.py` (in the folder) | A100 80GB, ~4 h |
| 4 | **Mixed batching** (prefill + decode in one step, as vLLM's chunked prefill) | [`a100_2026-11-23_mixed`](results/a100_2026-11-23_mixed/README.md) | `python bench/run_mixed_sweep.py bench/configs/rf2_mixed_a100_r{64,128,256}.yaml`; `python bench/run_multi_mixed_sweep.py bench/configs/multi_mixed_a100_r{64,128,256}.yaml` | `python analysis/mixed_tables.py ...` (command in the README) | A100 80GB, ~9 h |
| 5 | **Prefix paging**: copy cost, overlap with compute, time until a cold request can run; residency-policy simulation | [`a100_2026-11-23_paging`](results/a100_2026-11-23_paging/README.md) | `python bench/paging_timing.py --out <dir>`; `python bench/paging_sim_sweep.py --out <dir> --bw 26.28 --call-us 2.04` (CPU) | `python bench/paging_report.py` | A100 80GB, ~1 h; simulator ~10 min on CPU |
| 6 | **vLLM multi-adapter + paging correctness** (matches stock vLLM; correct under eviction and CUDA graphs) | [`vllm_multi_2026-11-24`](results/vllm_multi_2026-11-24/) | `bash scripts/ice/vllm_multi.sh <out> unit make step1 paged pagedsmall` | `compare.txt` in the folder | any GPU with 24 GB+, ~2 h |
| 7 | **End-to-end serving, single adapter** (0.5B and 7B; RankFuse vs stock vLLM; 3 trace seeds) | [`e2e_2026-11-29_icml`](results/e2e_2026-11-29_icml/README.md) | `python bench/e2e/run_system.py --system <sys> ...` per system (driver: `bench/e2e/jobs/icml_single.sbatch`) | `python bench/e2e/headline.py results/e2e_2026-11-29_icml` | H100 / H200, ~4 h per model |
| 8 | **End-to-end serving, Matryoshka multi-adapter with prefix paging** (headline: Qwen2.5-7B, 64 adapters, same adapter memory as stock) | [`vllm_multi_e2e_2026-11-29`](results/vllm_multi_e2e_2026-11-29/README.md) | `python bench/e2e_multi/run_multi.py --model q7 --r-max 128 --n-adapters 64 --systems stock-tier stock-full paged-eq ... --out <dir>` (rows: `plans/` in the folder; driver: `scripts/ice/vllm_multi_e2e.sbatch`) | `python bench/e2e_multi/build_tables.py results/vllm_multi_e2e_2026-11-29` | H100, ~4 h per row |
| 9 | **End-to-end serving, standard multi-LoRA** (100-1,000 adapters with fixed ranks) | [`e2e_multi_standard_2026-11-30`](results/e2e_multi_standard_2026-11-30/README.md) | `cd bench/e2e_multi && python run_standard.py ...` (rows: `plans/`; driver: `scripts/ice/vllm_multi_std.sbatch`) | `python bench/e2e_multi/build_tables.py results/e2e_multi_standard_2026-11-30` | A100-40GB / H100, ~4 h per row |
| 10 | **Accuracy vs rank** of trained Matryoshka adapters (Qwen2.5-0.5B, GSM8K and BoolQ) | [`quality_2026-11-24`](results/quality_2026-11-24/) | `scripts/quality/` (`mlora_train.py`, `eval_ranks.py`, `train_queue.sbatch`, `eval_job.sbatch`; separate env: `scripts/quality/env_mlora.sh`) | `scripts/quality/aggregate.py` | L40S / H100, ~20 GPU-h |

**Jobs on PACE.** The `.sbatch` / `.sh` drivers named above (in each result folder's `scripts/`, in
`bench/e2e/jobs/`, and in `scripts/ice/`) are the exact jobs we ran on PACE ICE. They contain our
scratch paths (`/storage/ice1/...`), so on another machine run the Python commands in the table
directly, or edit the paths at the top of the driver.

**Pre-generated adapters.** The serving runs use synthetic Matryoshka adapters (timing does not
depend on the values): `python scripts/make_adapters.py --model qwen2.5-0.5b --r-max 256 --out
$RF_ADAPTERS/synthetic_r256/qwen2.5-0.5b` (and `--model qwen2.5-7b`).

---

## 5. What is in the repository

```
rankfuse/                  the library
  interface.py             the single-adapter contract (MatryoshkaLoRA, @register, REGISTRY)
  reference.py             B0: fp32 reference, the correctness oracle
  multi.py                 multi-adapter contract: build_meta / MultiMeta (per-step tile table),
                           PagedWeights (weights behind a page table), MULTI_REGISTRY
  kernels/                 Triton kernels (final ones; kernels/ablations/ holds comparison variants)
    splitk.py              the split-K engine every kernel runs: the shrink and expand kernels,
                           launch settings, the multi-adapter MULTI mode, the vLLM RF1Launcher
    rankfuse_rf1.py        rf1_fused (RF1): padded-and-masked math as two fused kernels
    rankfuse_rf2_ranges.py rf2_ranges: rank skipping, one launch per rank bucket over sorted rows
    rankfuse_rf2_index.py  rf2_index: rank skipping inside the kernel, CUDA-graph safe (used in vLLM)
    rankfuse_multi.py      rf1_ma / rf2_ma_splitk (multi-adapter) and comparison variants
    tuned_a100.py          launch settings tuned on the A100 80GB PCIe
  baselines/               B1 padded (padded*.py), B3 vLLM's kernels (vllm_ops*.py),
                           B4 S-LoRA's CUDA kernel (slora_bgmv*.py, slora_ext/: vendored, Apache-2.0)
  paging/                  prefix paging: model_pages.py (ModelPageManager), bridge.py, policy_sim.py
  integration/             the vLLM 0.32 plugin: request rank over HTTP (frontend.py), rank policy
                           hook (rank_policy.py), single-adapter ops, rank-skip mode, multi-adapter
                           + paging (vllm_multi.py, multi_ops.py, paging.py)
  workloads.py, mixed_multi.py   seeded batches, rank mixes, mixed prefill+decode steps
examples/                  ready-to-run demos (start here)
tests/                     correctness and feature tests (pytest)
bench/                     experiment runners and configs (run_sweep, run_multi_sweep, run_mixed_sweep,
                           paging_*, e2e/ and e2e_multi/ serving harnesses)
analysis/                  table and plot builders
results/                   one folder per experiment (README.md lists the final ones)
scripts/                   adapter generator, PACE job scripts, quality (training / eval) scripts
docs/                      design notes: ALGORITHMS.md, MULTI_V2_DESIGN.md, PAGING_VLLM_DESIGN.md,
                           VLLM_MULTI.md, VLLM_LORA_NOTES.md, KERNEL_NOTES.md
```

Folders with non-final code or results have an `ablations/` subfolder whose README says what is
there and what replaced it.

### Which kernels are final

| Setting | Kernel | Why |
|---|---|---|
| One adapter, batch sorted by rank | `rf2_ranges` | fastest; falls back to `rf1_fused` on unsorted rows |
| One adapter, inside vLLM (CUDA graphs) | `rf2_index` | reads each token's rank at graph replay; the order is a static index |
| Many adapters | `rf1_ma` (default), `rf2_ma_splitk` (rank skipping in the multiply too) | Tony's split-K kernels in MULTI mode; ranks read at replay |

All of them run the same two kernels in `rankfuse/kernels/splitk.py`; they differ in which tokens
a block reads and how wide it runs. Design notes: [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md),
[`docs/MULTI_V2_DESIGN.md`](docs/MULTI_V2_DESIGN.md).

## 6. Conventions and extending

* Weights: `A_t [r_max, h_in]` and `B [r_max, h_out]`, so a rank-r prefix is contiguous in both.
* A batch is flattened to tokens; each token carries its rank (0 = no adapter).
* Every implementation returns only the LoRA delta and is checked against B0 by
  `tests/test_correctness.py` (single adapter) or `tests/test_multi_correctness.py` (multi-adapter)
  before it is benchmarked.

```python
from rankfuse.interface import register, apply_scale

@register("my_kernel", requires_cuda=True)
def my_kernel(x, lora, token_ranks):   # x [T, h_in]; lora.A_t [r_max, h_in]; lora.B [r_max, h_out]
    ...
    return apply_scale(y, lora, token_ranks)   # y [T, h_out]
```

Import the module from its package's `__init__.py`; it is then tested and benchmarked automatically.

## 7. Notes

* The B4 baseline vendors S-LoRA's `bgmv` CUDA kernel (`rankfuse/baselines/slora_ext/`, Apache-2.0,
  changes listed in each file header). B4 runs that decode kernel on every token; real S-LoRA uses a
  separate kernel for prompts, so B4's prefill numbers are not S-LoRA's.
* The MatryoshkaLoRA training method is reimplemented in `scripts/quality/` from the paper; the
  authors' repository has no license, so none of its code is included.
