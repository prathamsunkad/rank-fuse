#!/bin/bash
# Single-adapter sweeps on the final kernels (A100 80GB PCIe), from results/a100_2026-11-27_multi_final/scripts/final_job.sbatch.
# Submit from the worktree root, -p ice-gpu,coc-gpu --gres=gpu:a100:1 -C A100-80GB, with --export=ALL,MODE=...:
#   MODE=smoke (any GPU) | MODE=nov15 [TUNED=0] (rf2_ideal_bound, rf2_ideal, rf2_skew, as 15 Nov) | MODE=shapes RMAX=64|128|256 [TUNED=0] | MODE=rest (7418267 OOM remainder)
#SBATCH -J rf-single
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o results/a100_2026-11-29_single_final/source/logs/slurm-%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
WT=$(pwd)
OUT=results/a100_2026-11-29_single_final
LOGS=$OUT/source/logs
export TORCH_EXTENSIONS_DIR=$HOME/scratch/rankfuse/torch_ext/final_sweep
export TORCH_CUDA_ARCH_LIST="8.0;9.0"
source /storage/ice1/4/7/psunkad3/rankfuse/rf_paths.sh
source scripts/ice/env.sh
export PYTHONPATH=$WT
unset RANKFUSE_MULTI_TUNED RANKFUSE_TUNED
if [ "${TUNED:-1}" = 0 ]; then export RANKFUSE_TUNED=0; fi   # TUNED=0: ignore tuned_a100.py (default launch rules)

TAG=${MODE}${RMAX:+-r$RMAX}-t${TUNED:-1}-$SLURM_JOB_ID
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
print("RANKFUSE_TUNED", os.environ.get("RANKFUSE_TUNED"))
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

CFG=$OUT/scripts/configs
run() {  # runner config out
  if [ -s "$3" ]; then echo "$3 exists; refusing to append"; return 4; fi
  python "$1" "$2" --out "$3" 2>&1 | tee "$LOGS/$(basename "$3" .csv)-$SLURM_JOB_ID.out"
  return "${PIPESTATUS[0]}"
}
case "$MODE" in
  smoke)
    rc=0
    for f in tests/test_correctness.py tests/test_kernel_features.py tests/test_launch_plan_vs_splitk_pass.py tests/test_slora_bgmv.py tests/test_vllm_ops.py tests/test_sweep_config.py; do
      b=$(basename "$f" .py)
      timeout 1800 python -m pytest -q -rfEs --no-header -p no:cacheprovider --junitxml="$LOGS/$b-$TAG.xml" "$f" > "$LOGS/$b-$TAG.out" 2>&1
      [ $? = 0 ] || rc=1
      echo "== $f"; tail -n 3 "$LOGS/$b-$TAG.out"
    done
    run bench/run_mixed_sweep.py $CFG/single_smoke.yaml $OUT/source/smoke-$TAG.csv || rc=1
    run bench/run_sweep.py $CFG/rf2_ideal_bound.yaml $OUT/source/smoke-bound-$TAG.csv || rc=1
    exit $rc
    ;;
  nov15)
    rc=0
    for c in rf2_ideal_bound rf2_ideal rf2_skew; do run bench/run_sweep.py $CFG/$c.yaml $OUT/raw/$c-t${TUNED:-1}.csv || rc=1; done
    exit $rc
    ;;
  rest)   # job 7418267 OOM'd near the end; rerun only its missing rows
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    run bench/run_mixed_sweep.py $CFG/single_shapes_r256_rest.yaml $OUT/raw/single_shapes_r256-t1-rest.csv
    ;;
  shapes)
    run bench/run_mixed_sweep.py $CFG/single_shapes_r$RMAX.yaml $OUT/raw/single_shapes_r$RMAX-t${TUNED:-1}.csv
    ;;
esac
