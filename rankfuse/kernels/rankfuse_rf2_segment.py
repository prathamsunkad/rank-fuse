"""RF2, segment (`rf2_segment`): rank skipping over the batch's own token order.

In a serving batch the tokens of one request sit next to each other and share its rank. This
version keeps the batch order and rf1_fused's blocks of BM consecutive tokens. Each block reads
its tokens' ranks and runs at the smallest bucket (16/32/64/128/256 rank rows) covering its
maximum rank; a block spanning two requests takes the larger rank. Everything else is rf1_fused's
kernel (splitk.py, section 2), so the only additions are the rank read and the branch.
Rank-ordered requests make more blocks hold one rank, which is the scheduler's choice.

`rf2_segment_fw` is the control: the same compiled kernels with every block forced to the batch's
bucket. Nothing is skipped, so rf2_segment vs rf2_segment_fw measures skipping alone, and
rf2_segment_fw vs rf1_fused measures the rank read and branch.
"""

import torch

from rankfuse.interface import MatryoshkaLoRA, register
from rankfuse.kernels import splitk as rf
from rankfuse.kernels._common import check_layout, prepare_r_limit


def rf2_segment(x, A_t, B, token_ranks, r_limit, out=None, add=False, scale_table=None, slice_sizes=None, full_width=False):
    """Segment RF2 for one adapter or several output slices: out (+)= delta. full_width: the control
    (every block at the batch's bucket, nothing skipped)."""
    c = rf.check_call(x, A_t, B, token_ranks, out=out, add=add, slice_sizes=slice_sizes, r_limit=r_limit)
    if c.empty:
        return c.out
    return rf.launch(x, c.A_t, c.B, token_ranks, c.out, add, c.sizes, c.r_limit, c.width, scale_table,
                     rank_skip=True, force_rank=c.r_limit if full_width else 0)


def rf2_probe(x, A_t, B, token_ranks, r_limit, probe, out=None, add=False, scale_table=None, slice_sizes=None):
    """RF1's single width plus part of rank skipping, to time it: probe 1 adds the rank read, probe 2
    the read and one branch (rf2_probe_read, rf2_probe_branch)."""
    if probe not in (1, 2):
        raise ValueError(f"probe is 1 (rank read) or 2 (read and one branch), got {probe}")
    c = rf.check_call(x, A_t, B, token_ranks, out=out, add=add, slice_sizes=slice_sizes, r_limit=r_limit)
    if c.empty:
        return c.out
    return rf.launch(x, c.A_t, c.B, token_ranks, c.out, add, c.sizes, c.r_limit, c.width, scale_table,
                     rank_probe=probe, force_rank=c.r_limit if probe == 2 else 0)


@register("rf2_segment", requires_cuda=True, prepare=prepare_r_limit)
def rankfuse_rf2_segment(
    x: torch.Tensor,
    lora: MatryoshkaLoRA,
    token_ranks: torch.Tensor,
    r_limit: int | None = None,
    out: torch.Tensor | None = None,
    add: bool = False,
) -> torch.Tensor:
    """Segment RF2. r_limit (batch maximum rank) may be precomputed by the caller once per step;
    without it the call pays one host sync."""
    check_layout(x, lora, token_ranks)
    return rf2_segment(x, lora.A_t, lora.B, token_ranks, r_limit, out=out, add=add, scale_table=rf._scale_table(lora, x.device))


@register("rf2_segment_fw", requires_cuda=True, prepare=prepare_r_limit)
def rankfuse_rf2_segment_fw(
    x: torch.Tensor,
    lora: MatryoshkaLoRA,
    token_ranks: torch.Tensor,
    r_limit: int | None = None,
    out: torch.Tensor | None = None,
    add: bool = False,
) -> torch.Tensor:
    """rf2_segment at full width: the same kernels, nothing skipped."""
    check_layout(x, lora, token_ranks)
    return rf2_segment(x, lora.A_t, lora.B, token_ranks, r_limit, out=out, add=add,
                       scale_table=rf._scale_table(lora, x.device), full_width=True)


# Steps between rf1_fused and rf2_segment_fw, to see which one costs time: the rank read alone, then
# the read and one branch. Both compile a single width; rf2_segment_fw adds the other widths' arms.
@register("rf2_probe_read", requires_cuda=True, prepare=prepare_r_limit)
def rankfuse_rf2_probe_read(
    x: torch.Tensor,
    lora: MatryoshkaLoRA,
    token_ranks: torch.Tensor,
    r_limit: int | None = None,
    out: torch.Tensor | None = None,
    add: bool = False,
) -> torch.Tensor:
    check_layout(x, lora, token_ranks)
    return rf2_probe(x, lora.A_t, lora.B, token_ranks, r_limit, 1, out=out, add=add,
                     scale_table=rf._scale_table(lora, x.device))


@register("rf2_probe_branch", requires_cuda=True, prepare=prepare_r_limit)
def rankfuse_rf2_probe_branch(
    x: torch.Tensor,
    lora: MatryoshkaLoRA,
    token_ranks: torch.Tensor,
    r_limit: int | None = None,
    out: torch.Tensor | None = None,
    add: bool = False,
) -> torch.Tensor:
    check_layout(x, lora, token_ranks)
    return rf2_probe(x, lora.A_t, lora.B, token_ranks, r_limit, 2, out=out, add=add,
                     scale_table=rf._scale_table(lora, x.device))
