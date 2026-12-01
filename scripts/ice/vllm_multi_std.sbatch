#!/bin/bash
#SBATCH -J rf-std
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -C "H100|H200|A100-40GB"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH -t 06:00:00
#SBATCH -o /storage/ice1/4/7/psunkad3/rankfuse/wt/vllm-multi/results/e2e_multi_standard_2026-11-30/logs/slurm-%j.out
# Standard multi-LoRA (fixed rank per adapter) e2e sweep, one GPU. Each line of $PLAN is one run_multi.py call:
#   PLAN="q7 500 '8 16 32 64' 'stock paged-rf1' '0.5 1 1.5' '1 2 4' [extra run_standard flags]" ; sbatch --export=ALL,PLAN=...
# or PLAN_FILE=<file> with one such line per row.
set -uo pipefail
source /storage/ice1/4/7/psunkad3/rankfuse/wt/vllm-multi/scripts/ice/vllm_multi_e2e_common.sh
RES=$WT/results/e2e_multi_standard_2026-11-30
provenance "$RES/logs"
WORK=$LOCAL/work; mkdir -p "$WORK"
if [ -n "${PLAN_FILE:-}" ]; then mapfile -t ROWS < "$PLAN_FILE"; else mapfile -t ROWS <<< "$PLAN"; fi
for row in "${ROWS[@]}"; do
  [ -z "${row// }" ] && continue
  case $row in \#*) continue ;; esac
  eval "set -- $row"
  M=$1; N=$2; RK=$3; SYS=$4; AL=$5; RATES=$6; shift 6
  OUT=$RES/${TAGDIR:-}${M}_N${N}_r${RK// /-}
  W=$WORK/${M}_N${N}; mkdir -p "$OUT" "$W"
  echo "=== $(date +%T) $M N=$N ranks=[$RK] systems=[$SYS] alphas=[$AL] rates=[$RATES] $*"
  (cd bench/e2e_multi && python run_standard.py --model $M --n-adapters $N --ranks $RK --systems $SYS --alphas $AL \
      --rates $RATES --out "$OUT" --local "$W" "$@") 2>&1 | grep -v "^INFO.*POST\|aiohttp" 
  # keep per-request records and server logs as one archive per row (inode quota)
  tar -czf "$OUT/raw_${SLURM_JOB_ID}_$(date +%H%M%S).tar.gz" -C "$W" --exclude='*.jsonl.tmp*' runs $(cd "$W" && ls *.server.log 2>/dev/null) 2>/dev/null
  rm -rf "$W"
done
echo "=== done $(date +%T)"
