"""RankFuse Triton kernels.

Each kernel module registers its wrappers with `rankfuse.interface.register`, so
tests/test_correctness.py and bench/run_sweep.py pick them up automatically.

FINAL (this folder):

* splitk.py                - the split-K engine, registers nothing: the two kernels every RF1 and RF2
                             variant launches (a split-K shrink into an fp32 workspace, then an
                             expand that sums the partials, masks each token to its rank, scales
                             and writes or adds the output); `check_call` (inputs, out, batch
                             width), `launch` (the kernels over some rows at one width: "generic
                             RF1"), `splitk_pass`; the launch settings (`_config`: default rules,
                             overridden per (width, token range) by tuned_a100.py on the GPU it was
                             tuned on; RANKFUSE_TUNED=0 turns that off); the multi-adapter mode
                             (MULTI, section 7) and RF1Launcher, the vLLM plugin's cached RF1
                             launch (section 8).
* rankfuse_rf1.py          - rf1_fused: RF1, every token padded to the batch's width and masked
                             back to its own rank. The fusion control against B1.
* rankfuse_rf2_ranges.py   - rf2_ranges, the main single-adapter RF2: on rank-sorted rows, one
                             generic-RF1 launch per bucket over that bucket's contiguous rows, at its
                             own width and launch settings, on concurrent streams; rf2_ranges_seq
                             without streams.
* rankfuse_rf2_index.py    - rf2_index: per-block rank buckets chosen in the kernel over a sorted
                             index list, tokens left in batch order. The graph-safe RF2 the vLLM
                             rank-skip mode runs; rf2_index_fw is its full-width control.
* rankfuse_multi.py        - RF1-MA / RF2-MA (multi-adapter) on splitk.py's MULTI mode; its
                             docstring says which entries are final, comparison, control or legacy.

COMPARISON / ABLATION (ablations/; see ablations/README.md):

* rankfuse_rf2_segment.py  - rf2_segment: per-block rank buckets over the batch's own order (a
                             comparison column in the final tables); rf2_segment_fw, rf2_probe_read
                             and rf2_probe_branch: controls and diagnostics.
* rankfuse_rf2_bucketed.py - rf2_bucketed(_tuned, _seq): one launch per rank bucket through that
                             bucket's index, from a per-step CPU plan (a comparison column; not
                             graph-safe).
* rankfuse_ma.py           - the first multi-adapter kernels (not registered by default).

The RF2 variants differ only in which tokens a block reads and how wide it runs (splitk.py,
section 4). The earlier one-kernel designs (rf1_masked, rf1_single, rf2_ragged, rf2_fused,
rf2_splitk) have been removed; see results/RF1_HISTORY.md and results/RF2_HISTORY.md.

Triton is only imported when installed (it is unavailable on Windows/CPU-only machines), so
`import rankfuse` keeps working there and the kernels are simply absent from the registry.
"""

from importlib.util import find_spec

if find_spec("triton") is not None:
    # Final kernels (used by the paper's results and the vLLM plugin).
    from rankfuse.kernels import rankfuse_rf1, rankfuse_rf2_index, rankfuse_rf2_ranges  # noqa: F401
    # Comparison columns (rankfuse/kernels/ablations/): still registered, so the final tables rebuild.
    from rankfuse.kernels.ablations import rankfuse_rf2_bucketed, rankfuse_rf2_segment  # noqa: F401
