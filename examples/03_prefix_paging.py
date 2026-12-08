"""Example 3: prefix paging. Load only the rank pages a request needs, then run the kernel on them.

    python examples/03_prefix_paging.py [--frames 8]

Uses the real Qwen2.5-0.5B page layout: one page = 16 rank rows of one adapter for EVERY layer and
projection (q/k/v, o, gate/up, down; A and B), 17.6 MB in fp16. Four adapters at r_max 64 (4 pages
each, 16 pages in total) share a GPU pool of only --frames pages, separate from the KV cache.

What it shows, step by step:
  1. A cold rank-16 request is servable after ONE page copy; a cold rank-64 request needs four.
     The time until each can run is printed (one cudaMemcpyAsync per page from pinned memory).
  2. RankFuse's multi-adapter kernel (rf1_ma) reads the weights straight from the paged pool
     through the page table, and matches an fp32 reference built from the original weights.
  3. When the pool is full, the manager evicts the TOP page of the least-recently-used adapter
     that the current step does not use, so every adapter always keeps a prefix 0..k-1 of its
     pages and can still serve low-rank requests.

The paper's timings and the policy simulator are in results/a100_2026-11-23_paging/; the vLLM
integration (pool allocated before the KV cache, page budget instead of max_loras) is in
rankfuse/integration/paging.py.
"""

from __future__ import annotations

import argparse
import time

import torch
from _common import max_err, require_cuda

from rankfuse.multi import MULTI_REGISTRY, load_all
from rankfuse.paging.bridge import reference_delta
from rankfuse.paging.model_pages import ModelPageLayout, ModelPageManager, ModelSpec

R_MAX = 64


def step(mgr: ModelPageManager, ranks: dict[int, int]) -> float:
    """One serving step's paging work; returns ms until the step's pages are on the GPU."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    mgr.begin_step(list(ranks))
    mgr.ensure(ranks)
    mgr.wait_for_copies()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def show(mgr: ModelPageManager, adapters) -> None:
    for a in adapters:
        print(f"   adapter {a}: {mgr.resident_pages(a)} pages resident -> serves any rank <= {mgr.resident_rank(a)}")
    print(f"   free frames: {mgr.free_frames} of {mgr.num_frames}")


def check_kernel(mgr, weights, layer, group, adapters, ranks) -> None:
    """rf1_ma on the paged pool vs the fp32 reference from the original (unpaged) weights."""
    W = mgr.weights(layer, group)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(len(adapters), W.h_in, generator=gen).half().cuda()
    ta = torch.tensor([mgr.slot(a) for a in adapters], dtype=torch.int32, device="cuda")
    tr = torch.tensor(ranks, dtype=torch.int32, device="cuda")
    impl = MULTI_REGISTRY["rf1_ma"]
    y = impl(x, W, ta, tr, **impl.prepare(x, W, ta, tr))
    want = torch.zeros_like(y, dtype=torch.float32)
    for a in set(adapters):
        idx = [i for i, v in enumerate(adapters) if v == a]
        A, Bs = weights[a][(layer, group)]
        want[idx] = reference_delta(x[idx], A.cuda(), [b.cuda() for b in Bs], [ranks[i] for i in idx])
    print(f"   rf1_ma on layer {layer} {group}, read through the page table: max |err| vs fp32 = {max_err(y, want):.1e}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames", type=int, default=8, help="GPU pool size in pages (17.6 MB each)")
    a = p.parse_args()
    require_cuda()
    load_all(include_slora=False)

    L = ModelPageLayout(ModelSpec.qwen25("0.5B"))
    print(f"Qwen2.5-0.5B: {L.row_bytes() / 1e6:.2f} MB per rank row, {L.page_bytes() / 1e6:.1f} MB per page; "
          f"a rank-{R_MAX} adapter is {R_MAX // 16} pages ({L.adapter_bytes(R_MAX) / 1e6:.0f} MB)")
    mgr = ModelPageManager(L, a.frames, num_adapter_slots=4, r_max=R_MAX)
    print(f"GPU pool: {a.frames} frames ({a.frames * L.page_bytes() / 1e6:.0f} MB), 4 adapters registered "
          f"({4 * L.adapter_bytes(R_MAX) / 1e6:.0f} MB of pinned host pages)")
    weights = {}
    for ad in range(4):
        weights[ad] = L.random_weights(R_MAX, seed=ad)
        mgr.register_weights(ad, weights[ad], R_MAX)

    print("\n1) Cold start: adapter 0 at rank 16 (1 page) vs adapter 1 at rank 64 (4 pages)")
    ms16 = step(mgr, {0: 16})
    mgr.end_step()
    ms64 = step(mgr, {1: 64})
    mgr.end_step()
    print(f"   ready after {ms16:.2f} ms (rank 16)  vs  {ms64:.2f} ms (rank 64)")
    show(mgr, [0, 1])

    print("\n2) A step using both adapters: the kernel reads the pool through the page table")
    step(mgr, {0: 16, 1: 64})
    check_kernel(mgr, weights, 0, "qkv", [0, 1, 1, 0, 1], [16, 64, 3, 9, 40])
    check_kernel(mgr, weights, L.spec.num_layers - 1, "down", [1, 0], [64, 16])
    mgr.end_step()

    print("\n3) Adapter 2 at rank 64 and adapter 3 at rank 48: the pool fills, top pages get evicted")
    step(mgr, {2: 64, 3: 48})
    show(mgr, [0, 1, 2, 3])
    check_kernel(mgr, weights, 5, "gate_up", [2, 3, 2], [64, 48, 1])
    mgr.end_step()
    mgr.check_invariants()

    s = mgr.stats
    print(f"\nTotals: {s.page_loads} page loads ({s.bytes_copied / 1e6:.0f} MB copied in {s.copy_calls} copies), "
          f"{s.evictions} evictions")


if __name__ == "__main__":
    main()
