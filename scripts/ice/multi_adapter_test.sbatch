#!/bin/bash
# Correctness and paging tests for multi-adapter support.
#SBATCH -J rankfuse-ma-test
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --account=gts-smussmann3-paid
#SBATCH --qos=inferno
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o results/slurm-%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export RF_ENV="${RF_ENV:-$HOME/scratch/envs/rankfuse-ma}"   # Phoenix multi-adapter env (vLLM + CUDA 13 nvcc, from requirements-lock.txt)
source scripts/ice/env.sh
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RF_ROOT/cache/torch_extensions}"
python -m pytest -q tests/test_multi_adapter.py tests/test_multi_adapter_workloads.py tests/test_paging.py tests/test_multi_adapter_external_gpu.py
