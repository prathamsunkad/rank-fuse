"""RF1 (`rf1_fused`): B1's pad-and-mask math as the two split-K kernels of splitk.py.

What it computes. Like B1, every token is computed at the batch's rank width and then masked back to its own rank. The
masking identity (splitk.py, section 1) makes that exact, so RF1 does the same work as B1 and
reads the same single shared copy of the adapter. B1 vs RF1 measures how the work is run, not how
much work there is; skipping rank work is RF2's job.

How a call runs. rf1 -> splitk.check_call, which checks the inputs, allocates out if needed and
finds the batch's maximum rank (one host sync unless the caller passes r_limit) and its bucket
width -> splitk.launch at that width with every RF2 switch off ("generic RF1"), which looks up the
launch settings for that width and token count (splitk._config, the tuned table on its GPU),
allocates the fp32 workspace and launches the shrink and then the expand (splitk_pass).

What it saves over B1 (rankfuse/baselines/padded.py):

                        B1 (PyTorch)                      RF1
    kernel launches     ~6-7 (2 matmuls, mask, scale,     2 (shrink, expand)
                        add)
    intermediate v      written to and read from HBM      fp32 workspace in L2, then registers
                        between kernels
    rank mask, scale    separate elementwise kernels      inside the expand
    add into the output separate pass over [T, h_out]     inside the expand (add=True)
    shrink split        cuBLAS's choice                   split-K slices chosen per launch
    launch settings     cuBLAS heuristics per GPU         tuned per (width, token range) on one
                                                          A100 (tuned_a100.py); defaults elsewhere

Serving: pass r_limit (the batch's maximum rank, known to the scheduler) to remove the host sync;
the call is then CUDA-graph capturable. add=True adds into the base projection's output.
"""

import torch

from rankfuse.interface import MatryoshkaLoRA, register
from rankfuse.kernels import splitk
from rankfuse.kernels._common import check_layout, prepare_r_limit


def rf1(x, A_t, B, token_ranks, *, out=None, add=False, slice_sizes=None, r_limit=None, scale_table=None,
        split_k=None):
    """RF1 on raw tensors: out (+)= delta for one adapter, or several output slices sharing x.

    A_t [r_max, h_in] or [S, r_max, h_in]; B [r_max, h_out] or [S, r_max, n_max]; scale_table
    [r_max + 1] fp32 or None; split_k None (automatic) or about this many h_in slices. Options are
    described in splitk.py, section 5."""
    if split_k is not None and split_k < 1:
        raise ValueError(f"split_k must be None or positive, got {split_k}")
    c = splitk.check_call(x, A_t, B, token_ranks, out=out, add=add, slice_sizes=slice_sizes, r_limit=r_limit)
    if c.empty:
        return c.out
    return splitk.launch(x, c.A_t, c.B, token_ranks, c.out, add, c.sizes, c.r_limit, c.width, scale_table, split_k)


@register("rf1_fused", requires_cuda=True, prepare=prepare_r_limit)
def rankfuse_rf1(
    x: torch.Tensor,
    lora: MatryoshkaLoRA,
    token_ranks: torch.Tensor,
    r_limit: int | None = None,
    out: torch.Tensor | None = None,
    add: bool = False,
) -> torch.Tensor:
    """RF1 for one adapter (the registered kernel).

    r_limit: batch maximum rank. Leave it None in benchmarks so this pays the same single
    host sync as B1; a serving engine that knows request ranks should pass it in, which
    removes every host sync and makes the call CUDA-graph capturable.
    """
    check_layout(x, lora, token_ranks)
    return rf1(x, lora.A_t, lora.B, token_ranks, out=out, add=add, r_limit=r_limit,
               scale_table=splitk._scale_table(lora, x.device))
