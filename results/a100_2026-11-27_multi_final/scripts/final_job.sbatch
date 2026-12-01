#!/bin/bash
# Final-kernel multi-adapter sweep (A100 80GB PCIe), adapted from results/a100_2026-11-23_multi_v1/scripts/a100_job.sbatch.
# Submit from the worktree root:
#   sbatch -p ice-gpu,coc-gpu --gres=gpu:a100:1 -C A100-40GB --export=ALL,MODE=smoke  $F/scripts/final_job.sbatch
#   sbatch -p ice-gpu,coc-gpu --gres=gpu:a100:1 -C A100-80GB --export=ALL,MODE=sweep,RMAX=64 $F/scripts/final_job.sbatch
#   sbatch ... --export=ALL,MODE=ncu $F/scripts/final_job.sbatch
#SBATCH -J rf-final
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o results/a100_2026-11-27_multi_final/source/logs/slurm-%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
WT=$(pwd)
OUT=results/a100_2026-11-27_multi_final
LOGS=$OUT/source/logs
export TORCH_EXTENSIONS_DIR=$HOME/scratch/rankfuse/torch_ext/final_sweep
export TORCH_CUDA_ARCH_LIST="8.0;9.0"
source /storage/ice1/4/7/psunkad3/rankfuse/rf_paths.sh
source scripts/ice/env.sh
export PYTHONPATH=$WT
unset RANKFUSE_MULTI_TUNED RANKFUSE_TUNED   # defaults: multi tiles use their own settings; tuned table on for _config users

TAG=${MODE}${RMAX:+-r$RMAX}-$SLURM_JOB_ID
{
  echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is), MODE=$MODE RMAX=${RMAX:-}"
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv
  python - <<'PY'
import os, torch, triton, rankfuse
from rankfuse.kernels import rankfuse_fused as rf, rankfuse_multi as rm
print("rankfuse.__file__", rankfuse.__file__)
assert rankfuse.__file__.startswith(os.environ["PYTHONPATH"]), "rankfuse not imported from the worktree"
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
try:
    import vllm; print("vllm", vllm.__version__)
except Exception as e:
    print("vllm import failed:", e)
p = torch.cuda.get_device_properties(0)
name = torch.cuda.get_device_name()
print("device_name", repr(name), "sm", f"{p.major}.{p.minor}", "SMs", p.multi_processor_count, "mem_GiB", round(p.total_memory / 2**30, 1))
print("max_shared_mem (triton)", triton.runtime.driver.active.utils.get_device_properties(0)["max_shared_mem"])
print("tuned table: TUNED_GPU", repr(rf.TUNED_GPU), "entries", len(rf.TUNED), "applies on this GPU", name == rf.TUNED_GPU)
print("rankfuse_multi.MULTI_TUNED", rm.MULTI_TUNED, "MULTI_SPLIT_RULE", rm.MULTI_SPLIT_RULE)
print("TORCH_EXTENSIONS_DIR", os.environ.get("TORCH_EXTENSIONS_DIR"))
PY
  echo "git HEAD $(git rev-parse --short HEAD) branch $(git branch --show-current); kernels last changed $(git log -1 --format=%h -- rankfuse/kernels)"
  echo "uncommitted tracked diff: $(git diff HEAD --stat | tail -1)"
  echo "sha256 rankfuse_fused.py $(sha256sum rankfuse/kernels/rankfuse_fused.py | cut -c1-16) rankfuse_multi.py $(sha256sum rankfuse/kernels/rankfuse_multi.py | cut -c1-16) bgmv_config.h $(sha256sum rankfuse/baselines/slora_ext/bgmv/bgmv_config.h | cut -c1-16)"
} 2>&1 | tee "$LOGS/env-$TAG.txt"

NAME=$(python -c "import torch; print(torch.cuda.get_device_name())")
if [ "$NAME" != "NVIDIA A100 80GB PCIe" ]; then
  echo "device is '$NAME', not 'NVIDIA A100 80GB PCIe'"
  [ "$MODE" = smoke ] || exit 3
fi

case "$MODE" in
  smoke)
    python -c "from rankfuse.baselines import slora_bgmv as sb; import time; t=time.time(); sb._ext(); print(f'S-LoRA ext built/loaded in {time.time()-t:.0f}s')" 2>&1 | tee "$LOGS/build_ext-$TAG.out"
    rc=0
    for f in tests/test_multi_correctness.py tests/test_multi_graphs.py tests/test_slora_bgmv.py tests/test_multi_rmax.py tests/test_multi_v2.py tests/test_multi_v2_rf2.py tests/test_multi_v2_replay.py; do
      b=$(basename "$f" .py)
      timeout 1800 python -m pytest -q -rfEs --no-header -p no:cacheprovider --junitxml="$LOGS/$b-$TAG.xml" "$f" > "$LOGS/$b-$TAG.out" 2>&1
      [ $? = 0 ] || rc=1
      echo "== $f"; tail -n 3 "$LOGS/$b-$TAG.out"
    done
    python bench/run_multi_sweep.py $OUT/scripts/configs/multi_final_smoke.yaml --out "$OUT/source/smoke-$TAG.jsonl" 2>&1 | tee "$LOGS/sweep_smoke-$TAG.out"
    [ "${PIPESTATUS[0]}" = 0 ] || rc=1
    exit $rc
    ;;
  sweep)
    RAWF=$OUT/raw/multi-a100-r${RMAX}.jsonl
    if [ -s "$RAWF" ]; then echo "$RAWF exists; refusing to append"; exit 4; fi
    python bench/run_multi_sweep.py "$OUT/scripts/configs/multi_a100_final_r${RMAX}.yaml" --out "$RAWF" 2>&1 | tee "$LOGS/sweep_r${RMAX}-$TAG.out"
    exit "${PIPESTATUS[0]}"
    ;;
  ncu)
    bash "$OUT/scripts/ncu_all.sh" 2>&1 | tee "$LOGS/ncu-$TAG.out"
    ;;
esac
