#!/bin/bash
# Single-adapter kernels: rf2_ranges / rf2_index / rf1_fused vs padding (B1), vLLM's kernels (B3) and
# S-LoRA's kernel (B4) on Qwen2.5-7B and Llama-3.1-8B projections, r_max 64/128/256, mixed ranks.
# Paper: results/a100_2026-11-29_single_final (tables T1-T8, the "single-adapter kernels" result).
#   quick  ~20 min on one GPU: 4 projections, 4 batch sizes, 3 rank mixes, one seed
#   full   ~7 h on an A100 80GB PCIe: the exact paper sweeps (15 Nov configs with the tuned table on
#          and off, and all 8 projections x 7 batch sizes x 4 rank mixes x 3 seeds), then build_single.py
source "$(dirname "$0")/common.sh"
expect_a100
CFG=results/a100_2026-11-29_single_final/scripts/configs
if [ "$MODE" = quick ]; then
    python bench/run_mixed_sweep.py reproduce/configs/single_quick.yaml --out "$OUT/raw/single_quick.csv"
    python reproduce/summarize.py "$OUT/raw/single_quick.csv" --impls rf2_ranges,rf2_index,rf1_fused \
        --bases b1_padded,b3_vllm,b4_slora_copies --by r_max,phase | tee "$OUT/SUMMARY.md"
    echo "Paper (A100 80GB, all shapes): rf2_ranges vs B1 1.45-1.96x decode, 1.74-1.85x prefill; vs B3 2.1-5.1x;"
    echo "vs B4 2.6-3.8x decode. Compare the rf2_ranges rows above with results/a100_2026-11-29_single_final/TABLES.md (T4)."
else
    for c in rf2_ideal_bound rf2_ideal rf2_skew; do
        python bench/run_sweep.py "$CFG/$c.yaml" --out "$OUT/raw/$c-t1.csv"
        RANKFUSE_TUNED=0 python bench/run_sweep.py "$CFG/$c.yaml" --out "$OUT/raw/$c-t0.csv"
    done
    for R in 64 128 256; do
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            python bench/run_mixed_sweep.py "$CFG/single_shapes_r$R.yaml" --out "$OUT/raw/single_shapes_r$R-t1.csv"
    done
    python results/a100_2026-11-29_single_final/build_single.py
    echo "Tables: $OUT/TABLES.md (compare with results/a100_2026-11-29_single_final/TABLES.md)"
fi
