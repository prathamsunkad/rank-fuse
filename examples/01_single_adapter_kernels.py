"""Example 1: one Matryoshka adapter, every token at its own rank (single-adapter kernels).

    python examples/01_single_adapter_kernels.py [--r-max 128] [--requests 64] [--tokens 1]

One LoRA layer (4096 x 4096, fp16) and a batch where each request asks for its own rank
(mostly low ranks, a few at r_max, the `skew_low` mix). The batch is sorted by rank, as the
scheduler would hand it over. For each implementation it checks the output against the B0
reference and reports GPU time from CUDA-graph replay, the same timing the paper's kernel
sweeps use (results/a100_2026-11-29_single_final/).

    b1_padded    B1: PyTorch, every token padded to the batch's largest rank, then masked
    b3_vllm      B3: vLLM 0.32's own LoRA kernels, each rank a separate padded adapter (needs vLLM)
    rf1_fused    RankFuse RF1: B1's math as two fused split-K Triton kernels, no rank skipping
    rf2_index    RankFuse RF2: rank skipping inside the kernel, CUDA-graph safe (what vLLM runs)
    rf2_ranges   RankFuse RF2: one launch per rank bucket over sorted rows (the main RF2)

Expected on an A100 / H100 at r_max 128: every RankFuse kernel matches B0, and rf2_ranges is
roughly 1.5-2x faster than b1_padded and 2-3x faster than b3_vllm (exact numbers depend on the GPU).
Takes about a minute, most of it Triton compiling the kernels on first use.
"""

from __future__ import annotations

import argparse

import torch
from _common import graph_us, max_err, require_cuda, table

import rankfuse  # noqa: F401  (registers every implementation)
from rankfuse.interface import REGISTRY
from rankfuse.workloads import Workload, make_batch, make_lora

IMPLS = ["b1_padded", "b3_vllm", "rf1_fused", "rf2_index", "rf2_ranges"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--r-max", type=int, default=128, choices=[64, 128, 256])
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--tokens", type=int, default=1, help="tokens per request (1 = decode)")
    p.add_argument("--dist", default="skew_low", help="rank mix (rankfuse/workloads.py)")
    a = p.parse_args()
    require_cuda()

    w = Workload(a.requests, a.tokens, h_in=4096, h_out=4096, r_max=a.r_max, dist=a.dist, dtype="fp16",
                 request_order="sorted")
    lora, batch = make_lora(w, "cuda"), make_batch(w, "cuda")
    x, ranks = batch.x, batch.token_ranks
    counts = torch.bincount(ranks.cpu()).nonzero().flatten().tolist()
    print(f"{x.shape[0]} tokens, r_max {a.r_max}, ranks present: {counts}")

    want = REGISTRY["b0_reference"](x, lora, ranks)
    rows, base = [], None
    for name in IMPLS:
        impl = REGISTRY.get(name)
        if impl is None:
            rows.append([name, "-", "-", "-", "not available (b3_vllm needs vLLM installed)"])
            continue
        kw = impl.prepare(x, lora, ranks) if impl.prepare else {}  # per-step metadata, built once
        err = max_err(impl(x, lora, ranks, **kw), want)
        us = graph_us(impl, (x, lora, ranks), kw)
        base = base or us
        rows.append([name, f"{err:.1e}", f"{us:.1f}", f"{base / us:.2f}x", "ok" if err < 5e-2 else "MISMATCH"])
    print(table(rows, ["impl", "max |err| vs B0", "GPU us", "speedup vs B1", "check"]))


if __name__ == "__main__":
    main()
