#!/bin/bash
# Prefix paging: (1) pinned host-to-GPU copy cost and its fit, (2) how much a concurrent page copy slows
# RF1-MA, (3) time until a rank-r request on a cold adapter can run (prefix pages vs the whole adapter),
# and (4) the residency-policy simulation (stock vLLM slots, S-LoRA-style, whole-adapter, prefix paging).
# Paper: results/a100_2026-11-23_paging (tables/, figures/).
#   quick  ~15 min: the GPU timings with few repeats, and a shorter simulation (fewer requests)
#   full   ~1 h GPU + ~10 min CPU: the exact timings and the 6,912-configuration simulation
source "$(dirname "$0")/common.sh"
expect_a100
if [ "$MODE" = quick ]; then
    python bench/paging_timing.py --out "$OUT/source" --quick
    FIT=$(python bench/paging_report.py --src "$OUT/source" --tables "$OUT/tables" | tail -n 1)
    echo "copy-cost fit on this GPU: $FIT  (paper, A100 80GB: --bw 26.28 --call-us 2.04)"
    python bench/paging_sim_sweep.py --out "$OUT" $FIT --requests 6000 --warmup 2000
else
    python bench/paging_timing.py --out "$OUT/source"
    FIT=$(python bench/paging_report.py --src "$OUT/source" --tables "$OUT/tables" | tail -n 1)
    echo "copy-cost fit on this GPU: $FIT  (paper, A100 80GB: --bw 26.28 --call-us 2.04)"
    python bench/paging_sim_sweep.py --out "$OUT" --bw 26.28 --call-us 2.04   # the paper's fitted A100 costs
fi
echo "Timings: $OUT/tables/ (ready.md: time until a cold rank-r request can run; overlap.md; h2d.md)."
echo "Simulation: $OUT/tables/summary.md and $OUT/figures/. Compare with results/a100_2026-11-23_paging/README.md:"
echo "on the A100, a cold rank-16 request on 7B is servable after one page in 3.1 ms vs 49.4 ms for the whole"
echo "r_max-256 adapter (15.8x; ready.md), and prefix paging has the highest hit rate in every simulated setting."
