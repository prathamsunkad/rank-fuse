"""Example 2: many Matryoshka adapters in one batch, each request with its own adapter and rank.

    python examples/02_multi_adapter_kernels.py [--adapters 16] [--requests 128] [--tokens 1] [--r-max 128]

One LoRA layer (4096 x 4096, fp16). Requests pick an adapter with Zipf popularity (a few adapters
are popular) and a rank from the `skew_low` mix. The batch arrives in arrival order; each kernel's
`prepare` builds the per-step metadata (tokens sorted by adapter, a fixed-size tile table) outside
the timed call, as the vLLM plugin does once per step. For each implementation it checks the output
against the fp32 multi-adapter reference (b0_multi) and reports CUDA-graph GPU time, as the paper's
multi-adapter sweep does (results/a100_2026-11-27_multi_final/).

    b1_multi       B1: PyTorch, per adapter group, padded to the group's largest rank
    b3_multi       B3: vLLM 0.32's kernels, every (adapter, rank) pair its own slot padded to r_max
    rf1_ma         RankFuse RF1-MA: Tony's split-K kernels in MULTI mode; each tile reads its
                   tokens' ranks at run time and skips loading rank rows nobody in the tile needs
    rf2_ma_splitk  RankFuse RF2-MA: the same, and each tile also runs at its own rank width
                   (16/32/64/128/256), skipping the multiply work too

Then it lowers every rank to 8 and times again: with RankFuse the work follows the ranks,
with the baselines it does not (B3 always runs at r_max).

Expected on an A100 / H100: both RankFuse kernels match b0_multi; rf1_ma / rf2_ma_splitk are
roughly 2-4x faster than b3_multi at 16 adapters, and rf2_ma_splitk gets faster when ranks drop.
"""

from __future__ import annotations

import argparse

import torch
from _common import graph_us, max_err, require_cuda, table

from rankfuse.multi import MULTI_REGISTRY, MultiWorkload, load_all, make_batch, make_weights

IMPLS = ["b1_multi", "b3_multi", "rf1_ma", "rf2_ma_splitk"]


def run(x, W, ta, tr, title: str) -> None:
    want = MULTI_REGISTRY["b0_multi"](x, W, ta, tr)
    rows, base = [], None
    for name in IMPLS:
        impl = MULTI_REGISTRY.get(name)
        why = "needs vLLM installed" if impl is None else impl.unsupported(W)
        if why:
            rows.append([name, "-", "-", "-", f"not available ({why})"])
            continue
        kw = impl.prepare(x, W, ta, tr) if impl.prepare else {}
        err = max_err(impl(x, W, ta, tr, **kw), want)
        us = graph_us(impl, (x, W, ta, tr), kw)
        base = base or us
        rows.append([name, f"{err:.1e}", f"{us:.1f}", f"{base / us:.2f}x", "ok" if err < 5e-2 else "MISMATCH"])
    print(f"\n{title}")
    print(table(rows, ["impl", "max |err| vs B0", "GPU us", "speedup vs B1", "check"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapters", type=int, default=16)
    p.add_argument("--requests", type=int, default=128)
    p.add_argument("--tokens", type=int, default=1, help="tokens per request (1 = decode)")
    p.add_argument("--r-max", type=int, default=128, choices=[64, 128, 256])
    a = p.parse_args()
    require_cuda()
    load_all(include_slora=False)  # B4 (S-LoRA's CUDA kernel) JIT-builds an extension; see the README

    w = MultiWorkload(a.requests, a.tokens, a.adapters, popularity="zipf", dist="skew_low", h_in=4096,
                      h_out=4096, r_max=a.r_max, dtype="fp16")
    W = make_weights(w)  # N adapters at r_max behind an identity page table (PagedWeights.dense)
    x, ta, tr = make_batch(w)
    used = torch.unique(ta).numel()
    print(f"{x.shape[0]} tokens, {used} of {a.adapters} adapters used, r_max {a.r_max}")
    run(x, W, ta, tr, "Mixed ranks (skew_low):")

    tr8 = torch.where(tr > 0, torch.full_like(tr, 8), tr)
    run(x, W, ta, tr8, "Every request at rank 8 (same adapters, same tokens):")


if __name__ == "__main__":
    main()
