#!/bin/bash
# End-to-end serving, standard multi-LoRA (S-LoRA setting: 100-1,000 adapters, each with ONE fixed rank
# from {8,16,32,64}; power-law popularity; Poisson load): stock vLLM multi-LoRA vs RankFuse with paging
# (rf1_ma and rf2_ma_splitk).
# Paper: results/e2e_multi_standard_2026-11-30 (TABLES.md).
#   quick  ~20 min (tested on an A40 48GB): the smoke row (Qwen2.5-0.5B, 100 adapters, short runs)
#   full   ~12 h: the headline rows, Qwen2.5-7B, 500 adapters, Zipf 1, 3 trace seeds
#          (the paper's headline ran on an A100-40GB; on an H100 expect higher absolute numbers)
# Needs vLLM 0.32 and Hugging Face access to the Qwen2.5 Instruct models.
source "$(dirname "$0")/common.sh"
need_vllm
P=results/e2e_multi_standard_2026-11-30/plans
if [ "$MODE" = quick ]; then
    need_adapters qwen2.5-0.5b
    grep -v '^#' "$P/smoke.plan" | head -n 1 > "$OUT/rows.plan"
else
    need_adapters qwen2.5-7b
    grep -v '^#' "$P/q7_N500.plan" | grep -v '^ *$' > "$OUT/rows.plan"   # alpha 0.5/1/1.5 (seed 0), plus seeds 1 and 2 at alpha 1
fi
mkdir -p "$OUT/runs/logs"
run_standard_rows "$OUT/rows.plan"
python bench/e2e_multi/build_tables.py "$OUT/runs" --no-figs || true
echo "Tables: $OUT/runs/TABLES.md. Paper (A100-40GB, 7B, 500 adapters, ranks {8..64}, Zipf 1, 3 seeds): max throughput"
echo "10.7 req/s (rf2_ma_splitk) / 10.5 (rf1_ma) vs 3.1 for stock vLLM; goodput 7.8 / 7.3 vs 1.7 req/s."
echo "See results/e2e_multi_standard_2026-11-30/README.md."
finish
