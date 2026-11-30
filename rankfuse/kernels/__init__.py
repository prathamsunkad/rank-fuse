"""RankFuse Triton kernels.

Each kernel module registers its wrappers with `rankfuse.interface.register`, so
tests/test_correctness.py and bench/run_sweep.py pick them up automatically.

* splitk.py                - the split-K engine, registers nothing: the two kernels every RF1 and RF2
                             variant launches (a split-K shrink into an fp32 workspace, then an
                             expand that sums the partials, masks each token to its rank, scales
                             and writes or adds the output); `check_call` (inputs, out, batch
                             width), `launch` (the kernels over some rows at one width: "generic
                             RF1"), `splitk_pass`; and the launch settings (`_config`: default
                             rules, overridden per (width, token range) by tuned_a100.py on the GPU
                             it was tuned on; RANKFUSE_TUNED=0 turns that off).
* rankfuse_rf1.py          - rf1_fused: RF1, every token padded to the batch's width and masked
                             back to its own rank. The fusion control against B1.
* rankfuse_rf2_ranges.py   - rf2_ranges, the main RF2: on rank-sorted rows, one generic-RF1 launch per
                             bucket over that bucket's contiguous rows, at its own width and launch
                             settings, on concurrent streams; rf2_ranges_seq without streams.
* rankfuse_rf2_segment.py  - rf2_segment: per-block rank buckets over the batch's own order, chosen
                             at run time in the kernel. rf2_segment_fw is its full-width control;
                             rf2_probe_read and rf2_probe_branch split the cost of the rank read
                             and branch.
* rankfuse_rf2_index.py    - rf2_index: the same buckets over a sorted index list, tokens left in
                             batch order, and rf2_index_fw. For the sorted-index assumption.
* rankfuse_rf2_bucketed.py - rf2_bucketed: one launch per rank bucket through that bucket's index,
                             on concurrent streams, from a per-step CPU plan; rf2_bucketed_tuned
                             with per-bucket launch settings; rf2_bucketed_seq without streams.

The RF2 variants differ only in which tokens a block reads and how wide it runs (splitk.py,
section 4). The earlier one-kernel designs (rf1_masked, rf1_single, rf2_ragged, rf2_fused) have
been removed; see results/RF1_HISTORY.md and results/RF2_HISTORY.md.

Triton is only imported when installed (it is unavailable on Windows/CPU-only machines), so
`import rankfuse` keeps working there and the kernels are simply absent from the registry.
"""

from importlib.util import find_spec

if find_spec("triton") is not None:
    from rankfuse.kernels import rankfuse_rf1  # noqa: F401
    from rankfuse.kernels import rankfuse_rf2_bucketed, rankfuse_rf2_index, rankfuse_rf2_segment  # noqa: F401
    from rankfuse.kernels import rankfuse_rf2_ranges  # noqa: F401

