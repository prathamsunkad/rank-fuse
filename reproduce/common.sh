# Sourced by every reproduce/*.sh script. Usage of a script:  bash reproduce/<script>.sh [quick|full]
#   quick  a reduced grid: minutes, shows the same trends as the paper
#   full   the exact configuration behind the paper's numbers: hours (see reproduce/README.md)
# Output: reproduce/out/<script>-<mode>/ (override the parent with RF_REPRO_OUT).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
MODE=${1:-quick}
case "$MODE" in quick|full) ;; *) echo "usage: bash $0 [quick|full]"; exit 2 ;; esac
NAME=$(basename "$0" .sh)
OUT=${RF_REPRO_OUT:-$REPO/reproduce/out}/$NAME-$MODE
mkdir -p "$OUT/raw"
export RF_OUT="$OUT"   # the results' table builders write here instead of their own folder
GPU=$(python -c "import torch; print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'none')")
[ "$GPU" != none ] || { echo "no CUDA GPU visible"; exit 1; }
echo "== $NAME ($MODE) on $GPU -> $OUT"
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)" | tee "$OUT/versions.txt"
git rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null || true

# Kernel numbers in the paper are from an A100 80GB PCIe (the tuned launch table applies only there).
expect_a100() {
    if [ "$GPU" != "NVIDIA A100 80GB PCIe" ]; then
        echo "NOTE: the paper's kernel numbers are from an NVIDIA A100 80GB PCIe; on $GPU expect the same"
        echo "      trends (who wins, by roughly how much), not the same microseconds."
        export RF_ANY_GPU=1
    fi
}

# Serving runs need vLLM and synthetic Matryoshka adapters (timing does not depend on their values).
export RF_ADAPTERS=${RF_ADAPTERS:-$REPO/reproduce/out/adapters}
need_vllm() { python -c "import vllm" 2>/dev/null || { echo "this experiment needs vLLM 0.32 (pip install vllm==0.32.0)"; exit 1; }; }
need_adapters() {  # need_adapters qwen2.5-0.5b|qwen2.5-7b
    local d=$RF_ADAPTERS/synthetic_r256/$1
    if [ ! -f "$d/matryoshka-0/adapter_config.json" ]; then
        echo "== writing synthetic r_max-256 Matryoshka adapters for $1 -> $d"
        python scripts/make_adapters.py --model "$1" --r-max 256 --tiers 8 16 32 64 128 256 --out "$d" > "$OUT/make_adapters-$1.log"
    fi
}

# Serving runs that fail (server never ready, server exited, plugin inactive) are counted, the script
# carries on with the other systems, and finish() makes it exit 1 so a failed run never looks like a pass.
FAILS=0
note_fail() { echo "FAILED: $*"; FAILS=$((FAILS + 1)); }
finish() {
    if [ "$FAILS" -gt 0 ]; then echo "== $NAME ($MODE): $FAILS run(s) FAILED, see the lines marked FAILED above"; exit 1; fi
    echo "== $NAME ($MODE): all runs completed"
}
# The serving runners print '[tag] server not ready' / '[tag] exited' / 'plugin ... not active' and move on.
check_log() { grep -qE '\] (server )?(not ready|exited)|not active' "$1" && note_fail "$2 (log: $1)" || true; }

# run_multi_rows / run_standard_rows <plan file>: run every row of a serving plan (the format of
# results/*/plans/*.plan) into $OUT/runs/<row>/; the table builder reads $OUT/runs.
run_multi_rows() {
    local plan=$1; shift
    local row
    while IFS= read -r row; do
        [ -z "${row// }" ] && continue
        case $row in \#*) continue ;; esac
        eval "set -- $row"
        local M=$1 R=$2 N=$3 SYS=$4 TR=$5 RATES=$6; shift 6
        local dir="$OUT/runs/${M}_R${R}_N${N}"
        mkdir -p "$dir"
        echo "== run_multi: $M r_max $R, $N adapters, systems [$SYS], traces [$TR], rates [$RATES] $*"
        python bench/e2e_multi/run_multi.py --model "$M" --r-max "$R" --n-adapters "$N" --systems $SYS --traces $TR \
            --rates $RATES --out "$dir" --local "$OUT/work" "$@" 2>&1 | tee -a "$dir/run.log" \
            || note_fail "run_multi $M R$R N$N"
        check_log "$dir/run.log" "run_multi $M R$R N$N"
    done < "$plan"
}

run_standard_rows() {
    local plan=$1
    local row
    while IFS= read -r row; do
        [ -z "${row// }" ] && continue
        case $row in \#*) continue ;; esac
        eval "set -- $row"
        local M=$1 N=$2 RK=$3 SYS=$4 AL=$5 RATES=$6; shift 6
        local dir="$OUT/runs/${M}_N${N}_r${RK// /-}"
        mkdir -p "$dir"
        echo "== run_standard: $M, $N adapters, ranks [$RK], systems [$SYS], alphas [$AL], rates [$RATES] $*"
        (cd bench/e2e_multi && python run_standard.py --model "$M" --n-adapters "$N" --ranks $RK --systems $SYS \
            --alphas $AL --rates $RATES --out "$dir" --local "$OUT/work" "$@") 2>&1 | tee -a "$dir/run.log" \
            || note_fail "run_standard $M N$N"
        check_log "$dir/run.log" "run_standard $M N$N"
    done < "$plan"
}
