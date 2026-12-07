#!/bin/bash
#SBATCH -J rf-vm-gate
#SBATCH -p ice-gpu
#SBATCH -C HX00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH -t 02:30:00
#SBATCH -o /storage/ice1/4/7/psunkad3/rankfuse/wt/vllm-multi/results/vllm_multi_e2e_2026-11-29/gate/slurm-%j.out
# Correctness gate of wt/vllm-multi on the e47a27c kernels (Qwen2.5-0.5B, CUDA graphs on).
set -uo pipefail
source /storage/ice1/4/7/psunkad3/rankfuse/wt/vllm-multi/scripts/ice/vllm_multi_e2e_common.sh
OUT=$WT/results/vllm_multi_e2e_2026-11-29/gate
provenance "$OUT"
run() { local name=$1; shift; echo "== $name $(date +%T)"; env "$@" > "$OUT/$name.log" 2>&1; local rc=$?
        tail -n 2 "$OUT/$name.log"; [ $rc -eq 0 ] || echo "!! $name failed rc $rc"; }
RF="RANKFUSE_VLLM=1 RANKFUSE_MULTI=1"
run unit python -m pytest -x -q -p no:cacheprovider tests/test_vllm_multi.py tests/test_model_pages.py tests/test_paging_bridge.py tests/test_multi_graphs.py
for b in all waves; do
  run stock_graphs_$b python bench/vllm_multi_check.py run stock graphs $b "$OUT/stock_graphs_$b.json"
  run dense_graphs_$b $RF python bench/vllm_multi_check.py run dense graphs $b "$OUT/dense_graphs_$b.json"
  run denserf2_ma_splitk_graphs_$b $RF RANKFUSE_MULTI_KERNEL=rf2_ma_splitk python bench/vllm_multi_check.py run dense graphs $b "$OUT/denserf2_ma_splitk_graphs_$b.json"
  run paged_graphs_$b $RF RANKFUSE_PAGING=1 RANKFUSE_PAGE_FRAMES=200 VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/vllm_multi_check.py run paged graphs $b "$OUT/paged_graphs_$b.json"
  run pagedsmall_graphs_$b $RF RANKFUSE_PAGING=1 RANKFUSE_PAGE_FRAMES=20 VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/vllm_multi_check.py run paged graphs $b "$OUT/pagedsmall_graphs_$b.json"
done
run layer_pagedsmall $RF RANKFUSE_PAGING=1 RANKFUSE_PAGE_FRAMES=20 python bench/vllm_multi_layer_check.py "$OUT/layer_pagedsmall.out"
python bench/vllm_multi_check.py compare "$OUT" | tee "$OUT/compare.txt"
