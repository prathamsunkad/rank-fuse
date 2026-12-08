#!/bin/bash
# Multi-adapter kernels: rf1_ma / rf2_ma_splitk vs B1 / B3 (vLLM) / B4 (S-LoRA) with 1-256 adapters,
# per-request ranks, r_max 64/128/256; Nsight Compute DRAM bytes vs the ideal.
# Paper: results/a100_2026-11-27_multi_final (ALL_TABLES.md; the "multi-adapter kernels" result).
#   quick  ~30 min on one GPU: 3 shapes, 4 token counts, 1/16/64 adapters, Zipf popularity, one seed
#   full   ~7 h on an A100 80GB PCIe: the exact sweeps (9 shapes x 7 token counts x 5 adapter counts x
#          2 popularities x 3 rank mixes x 3 seeds per r_max), Nsight if `ncu` is installed, then build_tables.py
source "$(dirname "$0")/common.sh"
expect_a100
D=results/a100_2026-11-27_multi_final
if [ "$MODE" = quick ]; then
    for R in 64 128 256; do   # the multi sweep takes one r_max per config
        sed "s/^  r_max: .*/  r_max: $R/" reproduce/configs/multi_quick.yaml > "$OUT/multi_quick_r$R.yaml"
        python bench/run_multi_sweep.py "$OUT/multi_quick_r$R.yaml" --out "$OUT/raw/multi_quick.jsonl"
    done
    python reproduce/summarize.py "$OUT/raw/multi_quick.jsonl" --impls rf1_ma,rf2_ma_splitk \
        --bases b1_multi,b3_multi,b4_multi_copies --by r_max,phase,num_adapters | tee "$OUT/SUMMARY.md"
    echo "Paper (A100 80GB, all shapes): vs B3 (vLLM) the gap grows with the number of adapters, about 1.1-2.7x"
    echo "at 1 adapter and 3.4-4.6x at 16-256 adapters in decode. See $D/ALL_TABLES.md and README.md."
else
    for R in 64 128 256; do
        python bench/run_multi_sweep.py "$D/scripts/configs/multi_a100_final_r$R.yaml" --out "$OUT/raw/multi-a100-r$R.jsonl"
    done
    if command -v ncu > /dev/null; then
        mkdir -p "$OUT/source/ncu"
        NCU_OUT="$OUT/source/ncu" bash "$D/scripts/ncu_all.sh" || echo "Nsight step failed (needs profiling permission)"
    else
        echo "ncu not found: skipping the Nsight DRAM-byte table"
    fi
    python "$D/build_tables.py"
    echo "Tables: $OUT/ALL_TABLES.md (compare with $D/ALL_TABLES.md)"
fi
