#!/bin/bash
#SBATCH -J rf-vm-e2e
#SBATCH -p ice-gpu
#SBATCH -C HX00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH -t 04:00:00
#SBATCH -o /storage/ice1/4/7/psunkad3/rankfuse/wt/vllm-multi/results/vllm_multi_e2e_2026-11-29/logs/slurm-%j.out
# Multi-adapter e2e serving sweep, one GPU. Each line of $PLAN is one run_multi.py call:
#   PLAN="q05 64 16 'stock-tier rf1' 'zipf1_uniform' '16 64' [extra run_multi flags]" ; sbatch --export=ALL,PLAN=...
# or PLAN_FILE=<file> with one such line per row.
set -uo pipefail
source /storage/ice1/4/7/psunkad3/rankfuse/wt/vllm-multi/scripts/ice/vllm_multi_e2e_common.sh
RES=$WT/results/vllm_multi_e2e_2026-11-29
provenance "$RES/logs"
WORK=$LOCAL/work; mkdir -p "$WORK"
if [ -n "${PLAN_FILE:-}" ]; then mapfile -t ROWS < "$PLAN_FILE"; else mapfile -t ROWS <<< "$PLAN"; fi
for row in "${ROWS[@]}"; do
  [ -z "${row// }" ] && continue
  case $row in \#*) continue ;; esac
  eval "set -- $row"
  M=$1; R=$2; N=$3; SYS=$4; TR=$5; RATES=$6; shift 6
  OUT=$RES/${TAGDIR:-}${M}_R${R}_N${N}
  W=$WORK/${M}_R${R}_N${N}; mkdir -p "$OUT" "$W"
  echo "=== $(date +%T) $M R=$R N=$N systems=[$SYS] traces=[$TR] rates=[$RATES] $*"
  python bench/e2e_multi/run_multi.py --model $M --r-max $R --n-adapters $N --systems $SYS --traces $TR \
      --rates $RATES --out "$OUT" --local "$W" "$@" 2>&1 | grep -v "^INFO.*POST\|aiohttp" 
  # keep per-request records and server logs as one archive per row (inode quota)
  tar -czf "$OUT/raw_${SLURM_JOB_ID}_$(date +%H%M%S).tar.gz" -C "$W" --exclude='*.jsonl.tmp*' runs $(cd "$W" && ls *.server.log 2>/dev/null) 2>/dev/null
  rm -rf "$W"
done
echo "=== done $(date +%T)"
