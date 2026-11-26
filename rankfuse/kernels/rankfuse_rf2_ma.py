"""Rank-bucketed multi-adapter RF2, using RF1's flat and paged split-K kernels.

Build a plan once per batch and reuse it across layers. Plans fix the adapter and
rank bucket of each row; rebuild when either changes. All bucket launches are
sequential because the underlying RF1 kernels reuse cached scratch buffers.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rankfuse.kernels.rankfuse_ma import DEFAULT_BM, _output, rf1_ma, rf1_ma_flat


@dataclass(frozen=True)
class _Bucket:
    width: int
    indices: torch.Tensor
    adapters: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    limits: torch.Tensor
    tiles: int


class MultiAdapterPlan:
    """Plan token tiles for segment, index, bucketed or sorted-ranges scheduling.

    Planning copies metadata to the host and is intentionally outside graph
    capture. Segment uses the maximum rank of each consecutive adapter tile;
    index sorts each adapter by rank; bucketed groups each adapter by bucket;
    ranges requires rows already sorted by (adapter, bucket).
    """

    def __init__(self, adapter_ids: torch.Tensor, token_ranks: torch.Tensor,
                 r_max: int, strategy: str = "segment"):
        if strategy not in {"segment", "index", "bucketed", "ranges"}:
            raise ValueError(f"unknown RF2 strategy: {strategy}")
        if not 0 < r_max <= 256:
            raise ValueError("r_max must be between 1 and 256")
        ids = adapter_ids.detach().to(device="cpu", dtype=torch.int64).flatten().tolist()
        ranks = token_ranks.detach().to(device="cpu", dtype=torch.int64).flatten().tolist()
        if len(ids) != len(ranks) or any(a < 0 for a in ids) or any(r < 0 or r > r_max for r in ranks):
            raise ValueError("invalid adapter IDs or token ranks")
        self.num_tokens = len(ids)
        self.r_max = r_max
        self.max_adapter = max(ids, default=-1)
        self.strategy = strategy
        self.device = adapter_ids.device

        def width(rank: int) -> int:
            return max(16, 1 << (rank - 1).bit_length()) if rank else 16

        if strategy == "ranges" and any((ids[i], width(ranks[i])) > (ids[i + 1], width(ranks[i + 1]))
                                         for i in range(len(ids) - 1)):
            raise ValueError("ranges requires rows sorted by adapter and rank bucket")

        # Each record is a homogeneous adapter tile; segment respects the
        # original contiguous runs, while index sorts ranks within each adapter.
        records: list[tuple[int, int, list[int]]] = []
        if strategy == "segment":
            start = 0
            while start < len(ids):
                end = start + 1
                while end < len(ids) and ids[end] == ids[start]:
                    end += 1
                for pos in range(start, end, DEFAULT_BM):
                    rows = list(range(pos, min(pos + DEFAULT_BM, end)))
                    records.append((width(max(ranks[i] for i in rows)), ids[start], rows))
                start = end
        else:
            by_adapter: dict[int, list[int]] = {}
            for i, adapter in enumerate(ids):
                by_adapter.setdefault(adapter, []).append(i)
            for adapter, rows in by_adapter.items():
                if strategy == "index":
                    rows.sort(key=lambda i: ranks[i])
                    for pos in range(0, len(rows), DEFAULT_BM):
                        tile = rows[pos:pos + DEFAULT_BM]
                        records.append((width(max(ranks[i] for i in tile)), adapter, tile))
                else:
                    buckets: dict[int, list[int]] = {}
                    for i in rows:
                        buckets.setdefault(width(ranks[i]), []).append(i)
                    records.extend((bucket, adapter, indices) for bucket, indices in buckets.items())

        self.buckets: list[_Bucket] = []
        for bucket in sorted({record[0] for record in records}):
            selected = [(a, rows) for w, a, rows in records if w == bucket]
            indices: list[int] = []
            starts, lengths, adapters = [], [], []
            for adapter, rows in selected:
                starts.append(len(indices))
                lengths.append(len(rows))
                adapters.append(adapter)
                indices.extend(rows)
            def tensor(values, dtype=torch.int32):
                return torch.tensor(values, dtype=dtype, device=self.device)
            self.buckets.append(_Bucket(bucket, tensor(indices, torch.int64), tensor(adapters),
                                        tensor(starts), tensor(lengths), tensor([min(bucket, r_max)] * len(starts)),
                                        sum((length + DEFAULT_BM - 1) // DEFAULT_BM for length in lengths)))


def _run(x, token_ranks, plan, out, add, scales, launch, output_width, **kwargs):
    if plan.num_tokens != x.shape[0] or token_ranks.numel() != x.shape[0] or plan.device != x.device:
        raise ValueError("plan, input, and ranks must describe the same batch and device")
    result = _output(x, output_width, out, add)
    for bucket in plan.buckets:
        # Gathering and scattering retains original token order for all strategies.
        rows = bucket.indices
        batch_x = x.index_select(0, rows)
        batch_ranks = token_ranks.index_select(0, rows)
        delta = launch(batch_x, bucket.adapters, batch_ranks, scales=scales,
                       group_starts=bucket.starts, group_lens=bucket.lengths,
                       group_rank_limit=bucket.limits, _rank_width=bucket.width,
                       max_tiles=bucket.tiles, **kwargs)
        if add:
            delta = delta + result.index_select(0, rows)
        result.index_copy_(0, rows, delta)
    return result


def rf2_ma_flat(x, a_pool, b_pool, adapter_ids, token_ranks, *, scales,
                plan: MultiAdapterPlan | None = None, strategy="segment", out=None,
                add=False, slice_sizes=None, split_k=None, fp16_expand=None):
    """RF2 with dense adapter weights. The prepared plan is reusable across layers."""
    r_max = a_pool.shape[-2]
    if plan is None:
        plan = MultiAdapterPlan(adapter_ids, token_ranks, r_max, strategy)
    if plan.r_max != r_max or plan.max_adapter >= a_pool.shape[-3]:
        raise ValueError("plan rank does not match adapter weights")
    slices = a_pool.shape[0] if a_pool.ndim == 4 else 1
    sizes = tuple(slice_sizes) if slice_sizes is not None else (b_pool.shape[-1],) * slices
    def launch(batch_x, ids, ranks, **kw):
        return rf1_ma_flat(batch_x, a_pool, b_pool, ids, ranks, **kw)
    return _run(x, token_ranks, plan, out, add, scales, launch, sum(sizes),
                slice_sizes=slice_sizes, split_k=split_k, fp16_expand=fp16_expand)


def rf2_ma(x, pool, page_table, adapter_ids, token_ranks, *, h_in, h_out, r_max,
           scales, plan: MultiAdapterPlan | None = None, strategy="segment", out=None,
           add=False, slice_sizes=None, split_k=None, fp16_expand=None):
    """RF2 with prefix-paged adapter weights."""
    if plan is None:
        plan = MultiAdapterPlan(adapter_ids, token_ranks, r_max, strategy)
    if plan.r_max != r_max or plan.max_adapter >= page_table.shape[0]:
        raise ValueError("plan rank does not match adapter weights")
    def launch(batch_x, ids, ranks, **kw):
        return rf1_ma(batch_x, pool, page_table, ids, ranks, h_in=h_in, h_out=h_out, r_max=r_max, **kw)
    return _run(x, token_ranks, plan, out, add, scales, launch,
                sum(slice_sizes) if slice_sizes is not None else h_out,
                slice_sizes=slice_sizes, split_k=split_k, fp16_expand=fp16_expand)
