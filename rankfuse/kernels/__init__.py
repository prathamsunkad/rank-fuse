"""RankFuse Triton kernels.

Layout. This folder holds the final kernels: rankfuse_fused.py (the shared split-K pair, RF1, the
RF1Launcher the vLLM plugin uses), rankfuse_rf2_index.py, rankfuse_rf2_ranges.py, rankfuse_multi.py
(RF1-MA / RF2-MA, multi-adapter) and tuned_a100.py. Superseded variants and earlier designs live in
ablations/ (see ablations/README.md); they are still registered under their old names.

Each kernel module registers its wrappers with `rankfuse.interface.register`, so
tests/test_correctness.py and bench/run_sweep.py pick them up automatically.

Shared split-K base. rankfuse_fused.py holds the two kernels every current RF1 and RF2 variant
launches (`splitk_pass`, section 8 of its docstring): a split-K shrink into an fp32 workspace, then
one expand that sums the partials, masks each token to its rank, scales and writes or adds the
output. Launch settings come from `_config`: the default rules, overridden per (width, token range)
by rankfuse/kernels/tuned_a100.py on the GPU it was tuned on (RANKFUSE_TUNED=0 turns that off).
The variants differ only in how tokens are read and how wide each group runs:

FINAL (this folder):

* rankfuse_fused.py        - rf1_fused: RF1, every token padded to the batch's width and masked
                             back to its own rank. The fusion control against B1, and (RF1Launcher)
                             the Stage 1 vLLM default.
* rankfuse_rf2_index.py    - rf2_index: per-block rank buckets chosen in the kernel, over a sorted
                             index list, tokens left in batch order. The graph-safe RF2 the vLLM
                             rank-skip mode runs. rf2_index_fw: its full-width control (CONTROL ONLY).
* rankfuse_rf2_ranges.py   - rf2_ranges: on rank-sorted rows, one RF1 call per bucket over that
                             bucket's contiguous rows, at its own width and launch settings. The main
                             RF2 of the final kernel sweeps. rf2_ranges_seq: without streams (an
                             ablation column in the same tables).
* rankfuse_multi.py        - RF1-MA / RF2-MA (multi-adapter); its docstring says which entries are
                             final, comparison, control or unused.

COMPARISON / ABLATION (ablations/; see ablations/README.md):

* rankfuse_rf2_segment.py  - rf2_segment: the same buckets over the batch's own order (a comparison
                             column in the final tables); rf2_segment_fw, rf2_probe_read and
                             rf2_probe_branch: controls and diagnostics.
* rankfuse_rf2_bucketed.py - rf2_bucketed(_tuned, _seq): one launch per rank bucket through that
                             bucket's index, from a per-step CPU plan (a comparison column; not
                             graph-safe).
* rankfuse_rf2_splitk.py   - rf2_splitk: the first sorted split-K RF2.
* rankfuse_ma.py           - the first multi-adapter kernels.
* rankfuse_mask.py         - rf1_masked: the first RF1, one kernel whose programs each own a single
                             output tile, so every column tile recomputes the shrink.
* rankfuse_ragged.py       - rf2_ragged: the first RF2, rf1_masked's layout over a rank-sorted order.
* rankfuse_fused.py also keeps rf1_single and rf2_fused, the one-kernel path (sections 3-4), as
  ablations; its docstring marks every part as final, control, diagnostic or ablation.

Next TODOs: profile actual DRAM/L2 traffic, and check whether a serving engine (vLLM) can supply
rank-sorted batches or a rank-sorted index. Rank sorting aims to improve prefix reuse; it cannot
guarantee that a weight is physically loaded exactly once because output tiling and caches
determine the real loads.

Triton is only imported when installed (it is unavailable on Windows/CPU-only machines), so
`import rankfuse` keeps working there and the kernels are simply absent from the registry.
"""

from importlib.util import find_spec

if find_spec("triton") is not None:
    # Final kernels (used by the paper's results and the vLLM plugin).
    from rankfuse.kernels import rankfuse_fused, rankfuse_rf2_index, rankfuse_rf2_ranges  # noqa: F401
    # Ablations (rankfuse/kernels/ablations/): still registered, so old configs and tests run unchanged.
    from rankfuse.kernels.ablations import rankfuse_mask, rankfuse_ragged  # noqa: F401
    from rankfuse.kernels.ablations import rankfuse_rf2_bucketed, rankfuse_rf2_segment  # noqa: F401

