#!/bin/bash
# End-to-end serving, one Matryoshka adapter, per-request ranks: vLLM 0.32 + RankFuse (RF1, and rank
# skipping with rf2_index) vs stock vLLM (every rank tier its own padded adapter; or every request at
# r_max), plus the no-adapter base model as the ceiling. Open-loop Poisson load, rates up to saturation;
# throughput, goodput, TTFT / TPOT percentiles.
# Paper: results/e2e_2026-11-29_icml (headline.md).
#   quick  ~20 min on one GPU with 48 GB or more (tested on an L40S): Qwen2.5-0.5B, one trace seed, a short rate grid
#   full   ~4 h per model on an H100 / H200: Qwen2.5-0.5B and 7B, 3 trace seeds, the dense rate grid
# Needs vLLM 0.32 and Hugging Face access to the Qwen2.5 Instruct models.
source "$(dirname "$0")/common.sh"
need_vllm
T="8,16,32,64,128,256"
LEN="--prompt-len lognormal:256:0.8:16:2048 --output-len lognormal:128:0.7:8:512"
EA="--max-model-len 4096 --max-num-seqs 256 --gpu-memory-utilization 0.85 --seed 0 --no-enable-prefix-caching"
run_model() {  # run_model <q05|q7> <seeds> <rates> <client args>
    local key=$1 seeds=$2 rates=$3 ca=$4 model ad
    case $key in
        q05) model=Qwen/Qwen2.5-0.5B-Instruct; ad=qwen2.5-0.5b ;;
        q7)  model=Qwen/Qwen2.5-7B-Instruct;   ad=qwen2.5-7b ;;
    esac
    need_adapters "$ad"
    local dir="$OUT/${key}_B" tr="$OUT/${key}_B/traces" traces=""
    mkdir -p "$tr"
    for s in $seeds; do
        [ -f "$tr/uniform_s$s.jsonl" ] || python bench/e2e/gen_trace.py --out "$tr/uniform_s$s.jsonl" --n 3000 $LEN \
            --seed "$s" --arrival poisson --rank "uniform:$T"
        traces="$traces --trace $tr/uniform_s$s.jsonl"
    done
    python bench/e2e/node_check.py "$dir/node_check_start.json" || echo "WARNING: this GPU is slower than spec"
    for sys in rankfuse-skip rankfuse stock-pad stock-full base; do
        echo "== $key: $sys"
        python bench/e2e/run_system.py --system "$sys" --model "$model" --adapters-dir "$RF_ADAPTERS/synthetic_r256/$ad" \
            --r-max 256 $traces --rates $rates --out "$dir" --engine-args "$EA" --client-args "$ca" || note_fail "$key: $sys"
    done
}
if [ "$MODE" = quick ]; then
    run_model q05 "0" "inf 40 80" "--max-duration 20 --min-requests 150 --max-requests 600 --warmup 32 --warmup-grid --stop-when-saturated --drain-timeout 120"
else
    CA="--max-duration 40 --min-requests 300 --max-requests 2000 --warmup 64 --warmup-concurrency 32 --warmup-grid --stop-when-saturated --drain-timeout 240"
    run_model q05 "0 1 2" "inf 40 60 70 80 90 100 110 120" "$CA"
    run_model q7 "0 1 2" "inf 12 20 24 28 32 36 40 44 48 52" "$CA"
fi
for d in "$OUT"/*_B; do
    python bench/e2e/summarize.py "$d" --slo ttft0.5_tpot0.025 ttft0.5_tpot0.05 ttft1_tpot0.1 > "$d/summary.md" 2>&1 || true
done
python bench/e2e/headline.py "$OUT" | tee "$OUT/headline.md" || true
echo "Paper (H100, 7B, uniform ranks, 3 seeds): rank-skip RankFuse 39.0 req/s max throughput vs stock padded 27.5 and"
echo "stock at r_max 31.7 (1.42x / 1.23x); TPOT at 20 req/s 11.4 ms vs 31.9 / 17.6 ms. See results/e2e_2026-11-29_icml/headline.md."
finish
