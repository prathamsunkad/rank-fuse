#!/bin/bash
#SBATCH -J rf-p2-ncu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --account=gts-smussmann3-paid
#SBATCH --qos=inferno
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o results/slurm-%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export RF_ENV="${RF_ENV:-$HOME/scratch/envs/rankfuse-ma}"   # Phoenix multi-adapter env (vLLM + CUDA 13 nvcc, from requirements-lock.txt)
source scripts/ice/env.sh
module load cuda

mkdir -p results

echo "=== System & GPU Info ==="
nvidia-smi

python -c "import sys; print('Python version:', sys.version)"
python -c "import torch, triton; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Triton:', triton.__version__)"
python -c "import torch; dev = torch.cuda.get_device_name(); assert 'A100' in dev, f'Expected A100, got {dev}'; print('Device name:', dev)"

COMMIT="${COMMIT:-$(git rev-parse HEAD)}"
SNAP_DIR="$RF_ROOT/snap-$SLURM_JOB_ID"
git worktree add --detach "$SNAP_DIR" "$COMMIT"
cleanup() {
    cd "$SLURM_SUBMIT_DIR"
    git worktree remove --force "$SNAP_DIR" || rm -rf "$SNAP_DIR" || true
}
trap cleanup EXIT

cd "$SNAP_DIR"
export PYTHONPATH="$SNAP_DIR:${PYTHONPATH:-}"

python -c "import rankfuse; print('Snapshot commit:', '$COMMIT'); print('rankfuse file:', rankfuse.__file__); assert 'snap-' + '$SLURM_JOB_ID' in str(rankfuse.__file__), f'{rankfuse.__file__} not inside snap-$SLURM_JOB_ID'"

IMPL="${IMPL:-rf2_ma}"
RF2_STRATEGY="${RF2_STRATEGY:-bucketed}"
SEED="${SEED:-42}"
CASE_FILE="${CASE_FILE:-bench/configs/multi_adapter_ncu_cases.txt}"
OUT_DIR="${OUT_DIR:-$SLURM_SUBMIT_DIR/results/rf2_multi_adapter/ncu-${SLURM_JOB_ID}}"
mkdir -p "$OUT_DIR"

profile_one() {
    local TARGET_IMPL=$1
    local OUT=$2
    shift 2

    echo "=== Profiling $TARGET_IMPL -> $OUT ==="
    ncu --profile-from-start off --set full -o "$OUT" -f \
        python bench/multi_adapter_ncu_driver.py "$TARGET_IMPL" "$@"

    if [ ! -f "${OUT}.ncu-rep" ] && [ -f "${OUT}.ncu-repz" ]; then
        zstd -q -d -f "${OUT}.ncu-repz" -o "${OUT}.ncu-rep"
    fi

    ncu --import "${OUT}.ncu-rep" --page raw --csv --metrics \
gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sectors.sum,\
lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
launch__grid_size,launch__block_size,launch__registers_per_thread,\
launch__shared_mem_per_block_dynamic,launch__shared_mem_per_block_static,\
launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem \
    > "${OUT}.csv"
    echo "Wrote ${OUT}.csv"
}

export RF_FP16_EXPAND=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RF_ROOT/cache/torch_extensions}"

echo "=== Running NCU for $IMPL: cases=$CASE_FILE, strategy=$RF2_STRATEGY, seed=$SEED ==="
while read -r PHASE TOKENS ADAPTERS MIX POP; do
    [[ -z "$PHASE" || "$PHASE" == \#* ]] && continue
    NAME="${IMPL}-${PHASE}-t${TOKENS}-n${ADAPTERS}-${MIX}-${POP}-${RF2_STRATEGY}"
    profile_one "$IMPL" "${OUT_DIR}/${NAME}" "$TOKENS" "$ADAPTERS" 4096 4096 64 "$MIX" "$POP" \
        --phase "$PHASE" --seed "$SEED" --rf2-strategy "$RF2_STRATEGY"
done < "$CASE_FILE"

echo "=== NCU Job Complete for $IMPL ==="
