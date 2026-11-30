"""Multi-adapter preparation for the vendored S-LoRA CUDA BGMV operator.

Adapted from pratham/newmultiadapter's slora_bgmv_multi.py (S-LoRA c1ddf48).
Only preparation reads metadata on the host; the prepared call is graph-safe.
"""

from __future__ import annotations

import torch

from rankfuse.baselines import slora_bgmv as sb


def prepare(adapters, token_ranks, *, adapter_ids=None, mode: str, device, dtype):
    """Build the native pool and token-entry metadata for copies or shared weights."""
    first = adapters[0]
    r_max, h_in, h_out = first.r_max, first.h_in, first.h_out
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("S-LoRA CUDA BGMV requires fp16 or bf16")
    if h_in not in sb.WIDE_SIZES or h_out not in sb.WIDE_SIZES:
        raise ValueError(f"S-LoRA BGMV requires compiled hidden sizes: {sb.WIDE_SIZES}")
    if r_max <= 0 or r_max > 64 or r_max % 8:
        raise ValueError("S-LoRA BGMV requires r_max to be a multiple of 8 up to 64")
    if any((a.r_max, a.h_in, a.h_out) != (r_max, h_in, h_out) for a in adapters):
        raise ValueError("S-LoRA requires adapters with matching dimensions")
    width = next(n for n in sb.NARROW_SIZES if n >= r_max)
    ranks_cpu = token_ranks.detach().to("cpu", torch.int64)
    if ((ranks_cpu < 0) | (ranks_cpu > r_max)).any():
        raise ValueError("token rank outside adapter range")

    def scale(adapter, rank):
        return (adapters[adapter].scale_per_rank or {}).get(rank, 1.0) if rank else 0.0

    if mode == "copies":
        ids_cpu = adapter_ids.detach().to("cpu", torch.int64)
        if ids_cpu.numel() != ranks_cpu.numel() or ((ids_cpu < 0) | (ids_cpu >= len(adapters))).any():
            raise ValueError("invalid token adapter IDs")
        pairs = sorted({(int(a), int(r)) for a, r in zip(ids_cpu, ranks_cpu) if r > 0})
        stored = [((r + 7) // 8) * 8 for _, r in pairs]
        rows = sum(stored)
        A = torch.zeros((rows + 1, 1, h_in), device=device, dtype=dtype)
        B = torch.zeros((rows + 1, 1, h_out), device=device, dtype=dtype)
        starts, cursor = [], 0
        for (adapter, rank), padded in zip(pairs, stored):
            starts.append(cursor)
            A[cursor:cursor + rank, 0] = adapters[adapter].A_t[:rank].to(device=device, dtype=dtype)
            bt = torch.zeros((h_out, padded), device=device, dtype=dtype)
            bt[:, :rank] = adapters[adapter].B[:rank].T.to(device=device, dtype=dtype)
            B[cursor:cursor + padded, 0] = bt.reshape(padded, h_out)
            cursor += padded
        mapping = {pair: i for i, pair in enumerate(pairs)}
        entries = torch.tensor([mapping.get((int(a), int(r)), len(pairs)) for a, r in zip(ids_cpu, ranks_cpu)],
                               device=device, dtype=torch.int64)
        pool = sb.Pool(A, B, starts + [rows], stored + [0], stored + [0],
                       [scale(a, r) for a, r in pairs] + [0.0], [0], width, dtype, device)
    elif mode == "shared":
        A = torch.stack([a.A_t.to(device=device, dtype=dtype) for a in adapters]).reshape(-1, 1, h_in).contiguous()
        B = torch.stack([a.B.T.to(device=device, dtype=dtype).contiguous() for a in adapters]).reshape(-1, 1, h_out).contiguous()
        pairs = [(a, r) for a in range(len(adapters)) for r in range(r_max + 1)]
        pool = sb.Pool(A, B, [a * r_max for a, _ in pairs], [r for _, r in pairs],
                       [r_max if r else 0 for _, r in pairs], [scale(a, r) for a, r in pairs],
                       [0], width, dtype, device)
        entries = None
    else:
        raise ValueError(f"unknown S-LoRA pool mode: {mode}")
    sb._ext()  # Build before graph capture or timing.
    return {"native_pool": pool, "entries": entries, "v": torch.zeros((ranks_cpu.numel(), width), device=device, dtype=dtype)}


def forward(x, token_ranks, prepared, *, adapter_ids=None, out=None, add=False):
    """Run the native S-LoRA shrink and expand with prepared pool metadata."""
    pool = prepared["native_pool"]
    if x.shape[0] > sb.MAX_TOKENS:
        raise ValueError("S-LoRA BGMV token count exceeds CUDA grid limit")
    if out is None:
        if add:
            raise ValueError("add=True requires out")
        out = torch.empty((x.shape[0], pool.B.shape[-1]), device=x.device, dtype=x.dtype)
    if not add:
        out.zero_()
    if x.shape[0] == 0:
        return out
    entries = prepared["entries"]
    if entries is None:
        r_max = prepared["r_max"]
        entries = adapter_ids.to(torch.int64) * (r_max + 1) + token_ranks.to(torch.int64)
    return sb.apply(x.contiguous(), pool, entries, prepared["v"], out)
