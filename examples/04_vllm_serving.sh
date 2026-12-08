#!/bin/bash
# Example 4: serve several Matryoshka adapters with vLLM 0.32 + RankFuse (multi-adapter kernels and
# prefix paging), and send requests that each choose an adapter AND a rank over HTTP.
#
#   bash examples/04_vllm_serving.sh            # one GPU with >= 16 GB; needs vLLM 0.32 (see README)
#
# What it does:
#   1. writes 4 random Matryoshka adapters for Qwen2.5-0.5B-Instruct at r_max 64 (PEFT format)
#   2. starts `vllm serve` with the RankFuse plugin: RANKFUSE_MULTI=1 (multi-adapter kernels),
#      RANKFUSE_PAGING=1 with a pool of 8 pages (two adapters' worth), kernel rf2_ma_splitk
#   3. runs examples/04_client.py: requests to different adapters at ranks 8 / 32 / 64, sent as
#      {"model": "matryoshka-<a>", "vllm_xargs": {"matryoshka_rank": <r>}}
#   4. prints the plugin's start-up line and stops the server
# The adapters are random, so the generated text is not meaningful; the point is the request path.
# The paper's serving numbers come from bench/e2e_multi/run_multi.py (results/vllm_multi_e2e_2026-11-29/).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-${TMPDIR:-/tmp}/rankfuse_example4}
PORT=${PORT:-8011}
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
mkdir -p "$OUT"

echo "== 1. adapters -> $OUT/adapters"
python scripts/make_adapters.py --model qwen2.5-0.5b --r-max 64 --num-adapters 4 --out "$OUT/adapters" > "$OUT/make_adapters.log"
MODS=()
for a in 0 1 2 3; do MODS+=("matryoshka-$a=$OUT/adapters/matryoshka-$a"); done

echo "== 2. vLLM + RankFuse (multi-adapter, prefix paging) on port $PORT (log: $OUT/server.log)"
RANKFUSE_VLLM=1 RANKFUSE_MULTI=1 RANKFUSE_PAGING=1 RANKFUSE_PAGE_FRAMES=8 RANKFUSE_MULTI_KERNEL=rf2_ma_splitk \
setsid python bench/e2e/serve_vllm.py serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --max-model-len 2048 --max-num-seqs 64 --gpu-memory-utilization 0.6 --seed 0 \
    --enable-lora --max-lora-rank 64 --max-loras 4 --max-cpu-loras 4 \
    --compilation-config '{"cudagraph_specialize_lora": false}' \
    --lora-modules "${MODS[@]}" > "$OUT/server.log" 2>&1 &
SERVER=$!
# Stop the server's whole process group (API server + engine core), as bench/e2e/run_system.py does.
trap 'kill -INT -- -$SERVER 2>/dev/null; sleep 10; kill -KILL -- -$SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 450); do   # first start compiles and captures graphs: ~6 min on a cold cache
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "server exited; last lines of $OUT/server.log:"; tail -n 30 "$OUT/server.log"; exit 1; }
    sleep 2
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "server not ready after 15 min; see $OUT/server.log"; exit 1; }

echo "== 3. requests"
python examples/04_client.py --port "$PORT"

echo "== 4. plugin status from the server log"
grep -m1 "RankFuse multi-adapter plugin active" "$OUT/server.log" || echo "(plugin line not found: check $OUT/server.log)"
