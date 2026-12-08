#!/bin/bash
# Standard multi-LoRA kernels (the S-LoRA / Punica setting: every adapter has ONE fixed rank, no
# per-request rank): rf1_ma / rf2_ma_splitk vs B1 / B3 / B4 for fixed ranks 8-128 and mixed pools,
# Punica's four batch distributions (distinct, uniform, skewed, identical).
# Paper: results/a100_2026-11-29_multi_standard (STANDARD.md, tables S1-S7).
#   quick  ~15 min: the smoke grid (3 rank pools, 2 shapes, 3 token counts, 4 distributions)
#   full   ~4 h on an A100 80GB PCIe: the exact sweep, then build_standard.py
source "$(dirname "$0")/common.sh"
expect_a100
D=results/a100_2026-11-29_multi_standard
if [ "$MODE" = quick ]; then
    python "$D/scripts/run_standard_sweep.py" "$D/scripts/configs/standard_smoke.yaml" --out "$OUT/raw/standard-quick.jsonl"
    python reproduce/summarize.py "$OUT/raw/standard-quick.jsonl" --impls rf1_ma,rf2_ma_splitk \
        --bases b1_multi,b3_multi,b4_multi_copies --by rank_cfg,phase | tee "$OUT/SUMMARY.md"
    echo "Paper (A100 80GB): rf2_ma_splitk vs the best baseline per batch, decode 1.05-1.51x and prefill 1.33-2.72x;"
    echo "the gain is largest with mixed-rank pools. See $D/STANDARD.md (S1)."
else
    for part in fixed_low fixed128_mixed; do
        python "$D/scripts/run_standard_sweep.py" "$D/scripts/configs/standard_$part.yaml" --out "$OUT/raw/standard-$part.jsonl"
    done
    python "$D/build_standard.py"
    echo "Tables: $OUT/STANDARD.md (compare with $D/STANDARD.md)"
fi
