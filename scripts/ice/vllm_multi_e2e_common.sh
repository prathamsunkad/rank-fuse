# Sourced by the vllm_multi_e2e jobs: environment, node-local caches, provenance.
WT=/storage/ice1/4/7/psunkad3/rankfuse/wt/vllm-multi
cd "$WT"
source /storage/ice1/4/7/psunkad3/rankfuse/rf_paths.sh
source scripts/ice/env.sh
export PYTHONPATH=$WT
# Node-local compile caches: scratch is at 99% of its inode quota, so nothing compiled goes there.
LOCAL=${TMPDIR:-/tmp}/rf_vme2e_${SLURM_JOB_ID:-$$}
mkdir -p "$LOCAL"
export TORCH_EXTENSIONS_DIR=$LOCAL/torch_ext VLLM_CACHE_ROOT=$LOCAL/vllm TRITON_CACHE_DIR=$LOCAL/triton
export TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor
trap 'rm -rf "$LOCAL"' EXIT
python - <<'PY' || exit 1
import rankfuse, sys, hashlib
f = rankfuse.__file__
print("rankfuse from", f)
assert "/wt/vllm-multi/" in f, f
for k in ("rankfuse_fused", "rankfuse_multi"):
    p = f.rsplit("/", 1)[0] + f"/kernels/{k}.py"
    print(k, hashlib.sha256(open(p, "rb").read()).hexdigest())
PY
provenance() {  # provenance <out dir>
    mkdir -p "$1"
    { echo "date: $(date -Is)"; echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
      nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
      echo "HEAD: $(git rev-parse HEAD)"
      echo "kernels vs e47a27c: $(git diff --quiet e47a27c -- rankfuse/kernels/ && echo identical || echo DIFFERENT)"
      echo "tracked diff vs HEAD sha256: $(git diff HEAD | sha256sum | cut -c1-16)"
      python -c "import torch, triton, vllm; print('torch', torch.__version__, 'triton', triton.__version__, 'vllm', vllm.__version__)"
    } > "$1/provenance_${SLURM_JOB_ID:-local}.txt" 2>&1
    cat "$1/provenance_${SLURM_JOB_ID:-local}.txt"
}
