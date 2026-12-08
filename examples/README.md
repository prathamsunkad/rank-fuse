# Examples

Small, ready-to-run demos of what RankFuse does. Each runs in about a minute on one GPU (most of it
Triton compiling the kernels on first use) and prints what it checked and measured. They are
demos, not the paper's experiments: the full sweeps behind the paper's numbers are listed in the
top-level [README](../README.md#reproducing-the-papers-results).

| # | Example | What it shows | Needs |
|---|---|---|---|
| 1 | `python examples/01_single_adapter_kernels.py` | One adapter, every token at its own rank: RankFuse's RF1 / RF2 kernels vs padding (B1) and vLLM's kernels (B3), correctness vs the fp32 reference and CUDA-graph GPU time | CUDA GPU; vLLM optional (for B3) |
| 2 | `python examples/02_multi_adapter_kernels.py` | Many adapters with Zipf popularity, each request at its own rank: `rf1_ma` / `rf2_ma_splitk` vs B1 / B3, then the same batch with every rank lowered to 8 (RankFuse gets faster, the baselines do not) | CUDA GPU; vLLM optional (for B3) |
| 3 | `python examples/03_prefix_paging.py` | Prefix paging on the real Qwen2.5-0.5B page layout: a rank-16 request is servable after one page copy, a rank-64 one after four; the kernel reads weights through the page table; eviction removes top pages first | CUDA GPU (about 1 GB) |
| 4 | `bash examples/04_vllm_serving.sh` | vLLM 0.32 with the RankFuse plugin (multi-adapter kernels + prefix paging) serving 4 adapters; HTTP requests choose adapter and rank with `vllm_xargs: {"matryoshka_rank": r}` | CUDA GPU with 16 GB+, vLLM 0.32, `curl`, Hugging Face access to Qwen2.5-0.5B-Instruct |

Options: every Python example takes `--help` (for instance `--r-max 256`, `--tokens 128` for
prefill, `--adapters 64`, `--frames 4`).

## Running them

From the repository root, in the environment described in the top-level README:

```bash
python examples/01_single_adapter_kernels.py
python examples/02_multi_adapter_kernels.py
python examples/03_prefix_paging.py
bash examples/04_vllm_serving.sh
```

On PACE ICE, inside a GPU allocation:

```bash
salloc -p ice-gpu --gres=gpu:1 -C "H100|H200|A100-80GB" -t 0:30:00 --cpus-per-task=8 --mem=64G
source scripts/ice/env.sh && export PYTHONPATH=$PWD
python examples/01_single_adapter_kernels.py
```

## What to expect

* Examples 1-3 print a `check` column: `ok` means the kernel matched the fp32 reference (max
  absolute error below 5e-2 in fp16; typically around 1e-3). `MISMATCH` is a failure.
* Times are GPU microseconds from CUDA-graph replay with the L2 cache flushed, the method of the
  paper's kernel sweeps. Absolute numbers depend on the GPU; on an A100 or H100 the RankFuse
  kernels should beat B1 and B3 on these mixed-rank batches, by roughly the factors in the paper.
* The kernels' launch settings are tuned for one GPU (`rankfuse/kernels/tuned_a100.py`, the A100
  80GB PCIe); other GPUs use the default rules and are somewhat slower, but still correct.
* Example 4's adapters are random, so the generated text is not meaningful; the example shows the
  request path (adapter and rank per request) end to end.
