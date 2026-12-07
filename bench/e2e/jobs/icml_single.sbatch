#!/bin/bash
# ICML single-adapter end-to-end sweeps (part A of the paper: rank as a per-request knob).
#
#   sbatch --export=ALL,MODEL=q7,PART=B bench/e2e/jobs/icml_single.sbatch
#
# MODEL  q05 | q7
# PART   B  headline, 3 trace seeds (0, 1, 2) of the uniform-rank trace, for
#           base, stock-pad, stock-full, rankfuse (RF1), rankfuse-skip (rf2_index)
#        A  the other comparisons, seed 0: skewed ranks (stock-pad, rankfuse, rankfuse-skip),
#           fixed rank 8 (stock-r8 vs both RankFuse) and fixed rank 64 (stock-r64 vs both RankFuse),
#           plus base as the node reference
# Every system of one part runs in this one job, on one GPU. The job starts and ends with a
# node-speed check (bench/e2e/node_check.py) and stops early if the GPU is below 70% of spec.
# Changes vs 24 Nov: prefix caching off (rate points replay the same requests), dense rate grid
# near capacity with a queue-based saturation stop, one warm-up grid per server covering every
# kernel shape class, log-prob rank check.
#SBATCH -J rf-icml-e2e
#SBATCH -p ice-gpu
#SBATCH -C H100|H200
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o /storage/ice1/4/7/psunkad3/rankfuse/wt/e2e/results/e2e_2026-11-29_icml/slurm-%j.out
set -uo pipefail
WT=/storage/ice1/4/7/psunkad3/rankfuse/wt/e2e
cd "$WT"
source /storage/ice1/4/7/psunkad3/rankfuse/rf_paths.sh
source scripts/ice/env.sh
export PYTHONPATH=$WT TORCH_EXTENSIONS_DIR=$RF_SCRATCH/cache/torch_extensions_e2e VLLM_CACHE_ROOT=$RF_SCRATCH/cache/vllm_e2e
OUT=$WT/results/e2e_2026-11-29_icml/${MODEL}_${PART}
TR=$OUT/traces
mkdir -p "$TR"
echo "job $SLURM_JOB_ID on $(hostname) MODEL=$MODEL PART=$PART" | tee "$OUT/job.txt"

python bench/e2e/node_check.py "$OUT/node_check_start.json" || { echo "NODE TOO SLOW, aborting"; exit 3; }

case $MODEL in
  q05) M=Qwen/Qwen2.5-0.5B-Instruct; AD=$RF_ADAPTERS/synthetic_r256/qwen2.5-0.5b; RATES="inf 40 60 70 80 90 100 110 120" ;;
  q7)  M=Qwen/Qwen2.5-7B-Instruct;   AD=$RF_ADAPTERS/synthetic_r256/qwen2.5-7b;   RATES="inf 12 20 24 28 32 36 40 44 48 52" ;;
esac
EA="--max-model-len 4096 --max-num-seqs 256 --gpu-memory-utilization 0.85 --seed 0 --no-enable-prefix-caching"
CA="--max-duration 40 --min-requests 300 --max-requests 2000 --warmup 64 --warmup-concurrency 32 --warmup-grid --stop-when-saturated --drain-timeout 240"
LEN="--prompt-len lognormal:256:0.8:16:2048 --output-len lognormal:128:0.7:8:512"
gen() { [ -f "$TR/$1.jsonl" ] || python bench/e2e/gen_trace.py --out "$TR/$1.jsonl" --n 3000 $LEN "${@:2}" 2>/dev/null; }
T="8,16,32,64,128,256"
if [ "$PART" = B ]; then
  for s in 0 1 2; do gen uniform_s$s --seed $s --arrival poisson --rank uniform:$T; done
  U="--trace $TR/uniform_s0.jsonl --trace $TR/uniform_s1.jsonl --trace $TR/uniform_s2.jsonl"
  PLAN=("rankfuse-skip|$U" "rankfuse|$U" "stock-pad|$U" "stock-full|$U" "base|$U")
else
  gen skewed --seed 0 --arrival poisson --rank skewed:1:$T
  gen fixed8 --seed 0 --arrival poisson --rank fixed:8
  gen fixed64 --seed 0 --arrival poisson --rank fixed:64
  gen uniform_s0 --seed 0 --arrival poisson --rank uniform:$T
  RF="--trace $TR/skewed.jsonl --trace $TR/fixed8.jsonl --trace $TR/fixed64.jsonl"
  PLAN=("rankfuse-skip|$RF" "rankfuse|$RF" "stock-pad|--trace $TR/skewed.jsonl"
        "stock-r8|--trace $TR/fixed8.jsonl" "stock-r64|--trace $TR/fixed64.jsonl" "base|--trace $TR/uniform_s0.jsonl")
fi
git -C "$WT" rev-parse HEAD > "$OUT/commit.txt"; git -C "$WT" status --short >> "$OUT/commit.txt"
python -c "import vllm, torch, triton; print('vllm', vllm.__version__, 'torch', torch.__version__, 'triton', triton.__version__)" > "$OUT/versions.txt"
for entry in "${PLAN[@]}"; do
  sys=${entry%%|*}; traces=${entry#*|}
  echo "=== $sys $(date +%T)" | tee -a "$OUT/driver.log"
  python bench/e2e/run_system.py --system "$sys" --model "$M" --adapters-dir "$AD" --r-max 256 \
      $traces --rates $RATES --out "$OUT" --engine-args "$EA" --client-args "$CA" 2>&1 \
      | grep -v "^{" | tee -a "$OUT/driver.log" || echo "FAILED: $sys" | tee -a "$OUT/driver.log"
done
python bench/e2e/node_check.py "$OUT/node_check_end.json" || echo "NODE SLOW AT END" | tee -a "$OUT/driver.log"
python bench/e2e/summarize.py "$OUT" --slo ttft0.5_tpot0.025 ttft0.5_tpot0.05 ttft1_tpot0.1 > "$OUT/summary.md" 2>&1
echo "=== done $(date +%T)" | tee -a "$OUT/driver.log"
