#!/bin/bash
# Mixed batching: steps that hold prefill chunks and decode tokens together (as vLLM's chunked prefill),
# single adapter (rf2_ranges / rf1_fused / rf2_index vs B1 / B3 / B4) and many adapters (rf1_ma / RF2-MA
# vs B1 / B3 / B4 multi), r_max 64/128/256, with the per-step sort / prepare cost measured separately.
# Paper: results/a100_2026-11-23_mixed (SUMMARY.md).
#   quick  ~20 min: the smoke step grids (single and multi adapter)
#   full   ~9 h on an A100 80GB PCIe: the exact sweeps, then analysis/mixed_tables.py
source "$(dirname "$0")/common.sh"
expect_a100
if [ "$MODE" = quick ]; then
    python bench/run_mixed_sweep.py bench/configs/rf2_mixed_a100_smoke.yaml --out "$OUT/raw/single-mixed-quick.csv"
    python bench/run_multi_mixed_sweep.py bench/configs/multi_mixed_smoke.yaml --out "$OUT/raw/multi-mixed-quick.jsonl"
    {
        echo "## Single adapter"
        python reproduce/summarize.py "$OUT/raw/single-mixed-quick.csv" --impls rf2_ranges,rf1_fused \
            --bases b1_padded,b3_vllm --by r_max,lengths
        echo; echo "## Multi-adapter"
        python reproduce/summarize.py "$OUT/raw/multi-mixed-quick.jsonl" --impls rf1_ma,rf2_ma_splitk \
            --bases b1_multi,b3_multi --by r_max,lengths
    } | tee "$OUT/SUMMARY.md"
    echo "Paper (A100 80GB): single adapter rf2_ranges vs B3 1.9-5.1x, never slower; multi-adapter rf1_ma vs B3-multi"
    echo "2.4-7.1x, never slower. See results/a100_2026-11-23_mixed/SUMMARY.md."
else
    for R in 64 128 256; do
        python bench/run_mixed_sweep.py "bench/configs/rf2_mixed_a100_r$R.yaml" --out "$OUT/raw/single-mixed-r$R.csv"
        python bench/run_multi_mixed_sweep.py "bench/configs/multi_mixed_a100_r$R.yaml" --out "$OUT/raw/multi-mixed-r$R.jsonl"
    done
    python analysis/mixed_tables.py --single "$OUT"/raw/single-mixed-r*.csv --multi "$OUT"/raw/multi-mixed-r*.jsonl \
        --out "$OUT/SUMMARY.md"
    echo "Tables: $OUT/SUMMARY.md (compare with results/a100_2026-11-23_mixed/SUMMARY.md)"
fi
