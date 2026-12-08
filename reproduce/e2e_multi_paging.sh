#!/bin/bash
# End-to-end serving, MANY Matryoshka adapters with per-request ranks and prefix paging: stock vLLM
# multi-LoRA (one padded slot per (adapter, rank tier), or every request at r_max) vs RankFuse
# (multi-adapter kernels rf1_ma / rf2_ma_splitk; with prefix paging, the page pool the same size as stock's
# slot memory or smaller). Zipf adapter popularity, Poisson load up to saturation.
# Paper: results/vllm_multi_e2e_2026-11-29 (TABLES.md, fig_goodput_headline.png).
#   quick  ~25 min on one H100 / H200: the smoke rows (Qwen2.5-0.5B with 16 adapters, short runs)
#   full   ~12 h on an H100: the headline rows, Qwen2.5-7B, r_max 128, 64 adapters, 3 trace seeds
#          (q7_R128_N64*.plan); add more rows from results/vllm_multi_e2e_2026-11-29/plans/ as needed
# Needs vLLM 0.32 and Hugging Face access to the Qwen2.5 Instruct models.
source "$(dirname "$0")/common.sh"
need_vllm
P=results/vllm_multi_e2e_2026-11-29/plans
if [ "$MODE" = quick ]; then
    need_adapters qwen2.5-0.5b
    grep -v '^#' "$P/smoke.plan" | head -n 1 > "$OUT/rows.plan"   # q05, r_max 64, 16 adapters, every system, rates 16 and inf
else
    need_adapters qwen2.5-7b
    cat "$P/q7_R128_N64.plan" "$P/q7_R128_N64_run1.plan" "$P/q7_R128_N64_run2.plan" > "$OUT/rows.plan"
fi
mkdir -p "$OUT/runs/logs"
run_multi_rows "$OUT/rows.plan"
python bench/e2e_multi/build_tables.py "$OUT/runs" --no-figs || true
echo "Tables: $OUT/runs/TABLES.md. Paper (H100, 7B, 64 adapters, r_max 128, ranks skewed low, 3 seeds, same adapter memory):"
echo "goodput (TPOT <= 50 ms, TTFT <= 0.5 s) 14.9 req/s for RankFuse with paging vs 6.0 (stock, every request at r_max)"
echo "and 2.7 (stock, per-tier copies). See results/vllm_multi_e2e_2026-11-29/README.md."
finish
