"""B1: pad to the batch's largest rank, then mask the unasked for.
"""

import torch

from rankfuse.interface import MatryoshkaLoRA, apply_scale, register


def _prepare_r_b(x: torch.Tensor, lora: MatryoshkaLoRA, token_ranks: torch.Tensor) -> dict:
    return dict(r_b=int(token_ranks.max()))


@register("b1_padded", prepare=_prepare_r_b)
def padded(
    x: torch.Tensor,
    lora: MatryoshkaLoRA,
    token_ranks: torch.Tensor,
    r_b: int | None = None,
    out: torch.Tensor | None = None,
    add: bool = False,
) -> torch.Tensor:
    """r_b: batch maximum rank, if known (removes the host sync, so the call can be graph-captured).
    out: write the delta there, or with add=True add it in a separate pass, as a PyTorch layer would."""
    r = int(token_ranks.max()) if r_b is None else r_b
    v = x @ lora.A_t[:r].T  # [T, r]
    mask = torch.arange(r, device=x.device) < token_ranks.unsqueeze(1)  # [T, r]
    # mask out ranks over requested
    v = v * mask.to(v.dtype)
    y = v @ lora.B[:r]  # [T, h_out]
    y = apply_scale(y, lora, token_ranks)
    if out is None:
        return y
    return out.add_(y) if add else out.copy_(y)


def _padded_body(
    x: torch.Tensor, lora: MatryoshkaLoRA, token_ranks: torch.Tensor, r: int, scale_table: torch.Tensor | None
) -> torch.Tensor:
    """b1_padded without the host sync: r and the per-rank scale table are supplied."""
    v = x @ lora.A_t[:r].T
    mask = torch.arange(r, device=x.device) < token_ranks.unsqueeze(1)
    v = v * mask.to(v.dtype)
    y = v @ lora.B[:r]
    if scale_table is None:
        return y
    return y * scale_table[token_ranks.long()].unsqueeze(1).to(y.dtype)

