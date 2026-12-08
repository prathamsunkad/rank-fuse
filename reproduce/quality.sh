#!/bin/bash
# Accuracy vs rank of trained adapters on Qwen2.5-0.5B-Instruct (BoolQ shown here): one Matryoshka adapter
# trained with the exact nested loss (mlora_sum), evaluated at ranks 8 / 32 / 256, against an ordinary
# rank-8 LoRA and the base model. Supports the claim that rank is a usable per-request knob: one nested
# adapter matches separately trained adapters at each rank.
# Paper: the quality-vs-rank figure (BoolQ / GSM8K, 3 seeds; scripts in scripts/quality/).
#   quick  ~1 h on one GPU (24 GB+): BoolQ, 300 training steps per adapter, ranks 8/32/256, seed 42
#   full   ~20 GPU-h: the LR sweep, every variant (exact nested loss, sampled ranks, DyLoRA, the paper's
#          single-pass MatryoshkaLoRA, truncations), GSM8K and BoolQ, 3 seeds; see scripts/quality/plan.py
# Needs the SEPARATE quality environment (scripts/quality/requirements-quality.txt): torch 2.8, vLLM 0.11,
# lm-evaluation-harness 0.4.9.1. Activate it before running this script.
source "$(dirname "$0")/common.sh"
python -c "import lm_eval" 2>/dev/null || { echo "activate the quality environment first (scripts/quality/requirements-quality.txt)"; exit 1; }
MODEL=${QUALITY_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
Q=scripts/quality
if [ "$MODE" = full ]; then
    echo "The full study is a multi-job pipeline (scripts/quality/plan.py queue -> train_queue.sbatch ->"
    echo "plan.py select / manifest -> eval_job.sbatch -> aggregate.py); its exact steps, LR grids and seeds"
    echo "are in the quality results README. This script runs the quick check only."
    exit 0
fi
STEPS=${QUALITY_STEPS:-300}
python $Q/mlora_train.py --model "$MODEL" --task boolq --method mlora_sum --rank 256 --lr 1e-4 \
    --max-steps "$STEPS" --seed 42 --out "$OUT/raw/mlora_sum_r256"
python $Q/mlora_train.py --model "$MODEL" --task boolq --method lora --rank 8 --lr 1e-4 \
    --max-steps "$STEPS" --seed 42 --out "$OUT/raw/lora_r8"
python - "$OUT" "$MODEL" <<'PY'
import json, sys
out, model = sys.argv[1], sys.argv[2]
specs = [{"name": "base", "tasks": {"boolq": 0}, "base": True}]
specs += [{"name": f"nested_r{r}", "tasks": {"boolq": 0}, "lora_final": f"{out}/raw/mlora_sum_r256/lora_final.pt",
           "rank": r, "order": "prefix", "base_model": model} for r in (8, 32, 256)]
specs += [{"name": "lora_r8", "tasks": {"boolq": 0}, "lora_final": f"{out}/raw/lora_r8/lora_final.pt",
           "rank": 8, "order": "prefix", "base_model": model}]
json.dump(specs, open(f"{out}/manifest.json", "w"), indent=1)
PY
python $Q/eval_ranks.py --model "$MODEL" --manifest "$OUT/manifest.json" --out "$OUT/eval"
python - "$OUT/eval" <<'PY' | tee "$OUT/SUMMARY.md"
import glob, json, os, sys
print("| adapter | BoolQ acc |\n|---|---|")
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*__boolq.json"))):
    r = json.load(open(f)); res = r.get("results", {}).get("boolq", r)
    acc = res.get("acc,none", res.get("acc"))
    print(f"| {os.path.basename(f).split('__')[0]} | {acc:.3f} |" if isinstance(acc, float) else f"| {f} | ? |")
PY
echo "Paper (3 seeds, full training): BoolQ base 67.7%; separate LoRA r8 82.9%; nested-loss adapter 81.0 / 83.2 / 83.1% at"
echo "r 8 / 32 / 256. A short quick run reaches lower absolute accuracy but should show the nested adapter close to"
echo "the separately trained one at each rank."
