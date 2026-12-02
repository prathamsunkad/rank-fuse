#!/bin/bash
#SBATCH -J rf-p2-sweep
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --account=gts-smussmann3-paid
#SBATCH --qos=inferno
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o results/slurm-%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export RF_ENV="${RF_ENV:-$HOME/scratch/envs/rankfuse-ma}"   # Phoenix multi-adapter env (vLLM + CUDA 13 nvcc, from requirements-lock.txt)
source scripts/ice/env.sh

mkdir -p results
mkdir -p results/rf2_multi_adapter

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

PHASE="${PHASE:-all}"
N_ADAPTERS="${N_ADAPTERS:-1,4,16,64,256}"
N_ADAPTERS="${N_ADAPTERS//_/,}"
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-340}"
RF2_STRATEGY="${RF2_STRATEGY:-bucketed}"
SEED="${SEED:-42}"
MODE="${MODE:-sweep}"
REPLAYS="${REPLAYS:-200}"
EXTRA_ARGS=()
if [[ "$MODE" == "smoke" ]]; then
    N_ADAPTERS="${N_ADAPTERS_SMOKE:-4}"
    REPLAYS="${REPLAYS_SMOKE:-10}"
    EXTRA_ARGS+=(--smoke)
elif [[ "$MODE" != "sweep" ]]; then
    echo "Unknown MODE: $MODE" >&2
    exit 1
fi
OUT_CSV="${OUT_CSV:-results/rf2_multi_adapter/sweep-${RF2_STRATEGY}-${SLURM_JOB_ID}.csv}"

if [[ "$OUT_CSV" != /* ]]; then
    OUT_CSV="$SLURM_SUBMIT_DIR/$OUT_CSV"
fi

mkdir -p "$(dirname "$OUT_CSV")"

export RF_FP16_EXPAND=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RF_ROOT/cache/torch_extensions}"

echo "=== Running Multi-Adapter Sweep -> $OUT_CSV (phase=$PHASE, n_adapters=$N_ADAPTERS, budget=${TIME_BUDGET_MIN}m) ==="
python bench/multi_adapter_sweep.py \
    --out "$OUT_CSV" \
    --phase "$PHASE" \
    --n-adapters "$N_ADAPTERS" \
    --rf2-strategy "$RF2_STRATEGY" \
    --seed "$SEED" \
    --time-budget-min "$TIME_BUDGET_MIN" \
    --replays "$REPLAYS" \
    "${EXTRA_ARGS[@]}"

echo "=== Multi-Adapter Sweep Job Complete ==="
