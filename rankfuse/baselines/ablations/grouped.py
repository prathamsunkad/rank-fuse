"""B2: group tokens by rank and run one matmul pair per rank group.

No wasted FLOPs, but one pair of launches per distinct rank, smaller matmuls, and x/y are
gathered and scattered once per group. Tests whether splitting the batch costs more than
B1's padding wastes (Claim 2).

Without `groups`, the grouping (unique ranks + index lists) is computed on every call, with a host
sync, the way naive serving code would. `prepare` builds the groups once per step instead, as a
scheduler would; with them passed in the call has no host sync, so the benchmark harness captures
it in a CUDA graph like every other implementation. That graph-timed run is what the 26 Oct
sweeps called B2g (then a separate self-graphing baseline, b2_grouped_graphed, since removed).

TODO: add `b2_prepared`, which accepts groups prepared by the batch scheduler and reuses them
across all LoRA projections/layers while that batch layout is unchanged. Groups belong to a
batch layout, not to the model forever. Keep its computation as ordinary PyTorch: gather, two
matmuls, and scatter for each distinct rank. A separate optional `b2_fused_groups` may replace
each group's two matmuls with one fused kernel, but it would still launch once per rank group.
"""

import torch

from rankfuse.interface import MatryoshkaLoRA, register


def _groups(token_ranks: torch.Tensor) -> list[tuple[int, torch.Tensor]]:
    groups = []
    for r in torch.unique(token_ranks).tolist():
        if r == 0:
            continue
        groups.append((r, torch.nonzero(token_ranks == r).squeeze(1)))
    return groups


def _prepare_groups(x: torch.Tensor, lora: MatryoshkaLoRA, token_ranks: torch.Tensor) -> dict:
    return dict(groups=_groups(token_ranks))


@register("b2_grouped", prepare=_prepare_groups)
def grouped(
    x: torch.Tensor,
    lora: MatryoshkaLoRA,
    token_ranks: torch.Tensor,
    groups: list[tuple[int, torch.Tensor]] | None = None,
    out: torch.Tensor | None = None,
    add: bool = False,
) -> torch.Tensor:
    """Per distinct rank r: gather its tokens, two matmuls at width r, scatter back.

    groups: (rank, token indices) for every nonzero rank, from prepare; None regroups here (host
    sync). out: write the delta there, or with add=True add it in; rank-0 rows get zeros (write)
    or are left alone (add). The per-rank scale is applied per group as a plain number, so no
    table is built inside the call (a CUDA-graph capture cannot copy host data)."""
    if groups is None:
        groups = _groups(token_ranks)
    if out is None:
        if add:
            raise ValueError("add=True needs an existing out to add into")
        out = torch.zeros(x.shape[0], lora.h_out, dtype=x.dtype, device=x.device)
    elif not add:
        out.zero_()
    for r, idx in groups:
        y = (x.index_select(0, idx) @ lora.A_t[:r].T) @ lora.B[:r]
        if lora.scale_per_rank is not None:  # ranks missing from the table scale to 0, as in apply_scale
            y = y * lora.scale_per_rank.get(r, 0.0)
        if add:
            out.index_add_(0, idx, y)
        else:
            out.index_copy_(0, idx, y)
    return out
