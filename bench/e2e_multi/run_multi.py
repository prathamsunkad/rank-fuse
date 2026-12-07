"""Multi-adapter end-to-end serving sweep (claim B): stock vLLM multi-LoRA vs RankFuse dense / paged.

    python bench/e2e_multi/run_multi.py --model q05 --r-max 256 --n-adapters 64 \
        --systems stock-tier stock-full rf1 rf2 paged-fit paged-small \
        --traces zipf1_uniform zipf1_skewlow zipf1_allmax uni_uniform \
        --rates 8 16 32 64 --out <dir> [--local <node-local dir>]

Everything else (open-loop client, trace format, metrics, summary format) is the e2e harness of
wt/e2e/bench/e2e, copied unmodified next to this file (COPIED_FROM_E2E.sha256).

Adapters. N logical adapters `matryoshka-{a}` (a < N), all backed by ONE physical synthetic
Matryoshka adapter per model ($RF_ADAPTERS/synthetic_r256/<model>; seed 0, alpha = r). For
r_max R the full adapter is its rank-R prefix copy (`matryoshka-0-r{R}`, or `matryoshka-0` at
256) and tier t is `matryoshka-0-r{t}`. vLLM gives every name its own lora_int_id, CPU-cache entry
and GPU slot / pages, so serving cost is that of N distinct adapters (kernels and copies do not
depend on the values); only disk reads hit the OS page cache for the same file on every system.
No new files are written (scratch is at its inode quota).

Systems (all vLLM 0.32, one GPU, the same engine flags):

    base         no LoRA (the ceiling)
    stock-tier   stock vLLM, max_lora_rank R, one registered adapter per (adapter, tier):
                 `matryoshka-{a}-r{t}` (N x T names), M slots (max_loras), each padded to R:
                 mixed ranks the only way stock vLLM can serve them
    stock-full   stock vLLM, max_lora_rank R, one r_max copy per adapter, every request at R
                 (ignores the requested rank: the padded upper bound of stock throughput)
    rf1 / rf2    RankFuse multi-adapter dense (RANKFUSE_MULTI=1), vLLM's M slots, one copy per
                 adapter, the request's rank via vllm_xargs; kernel rf1_ma / rf2_ma_splitk
    paged-fit    RankFuse + prefix paging, the pool holds all N adapters at full rank
    paged-eq     RankFuse + prefix paging, the pool = stock's slot memory (M x R)
    paged-small  RankFuse + prefix paging, the pool = 1/4 of paged-eq (forces evictions)
    (paged-* use PAGED_KERNEL, default rf1_ma; --paged-kernel)

Sizing (the same rule on every system, see sizes()): M = min(names, 64, pow2 floor of SLOT_GB /
slot bytes), names = N (N x T for stock-tier); host CPU cache (max_cpu_loras) = min(names, HOST_GB / bytes per entry) and >= M.

Traces (unit-rate, gen_trace.py; generated into --local): <pop>_<mix>, pop = uni (uniform over N)
or zipf1 (Zipf a = 1), mix = uniform (uniform over tiers <= R), skewlow (skewed:1 over the tiers),
allmax (fixed R). Same seed => the same arrivals, prompts and lengths in every trace.

Per rate point: client summary line in summary.jsonl (as the e2e harness), plus a stats line in
stats.jsonl: the difference of the engine's adapter-traffic counters (rankfuse/integration/
serve_stats.py, RANKFUSE_STATS_FILE) over the point: disk loads, slot loads, and for paging the
page loads, evictions, bytes copied, budget skips, cold deferrals, prefetches.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import client as C  # noqa: E402
import gen_trace as GT  # noqa: E402
import memory as MEM  # noqa: E402
from run_system import free_port, start_server, stop_server  # noqa: E402

MODELS = {
    "q05": dict(model="Qwen/Qwen2.5-0.5B-Instruct", ad="qwen2.5-0.5b", dims=dict(h=896, i=4864, L=24, kv=128)),
    "q7": dict(model="Qwen/Qwen2.5-7B-Instruct", ad="qwen2.5-7b", dims=dict(h=3584, i=18944, L=28, kv=512)),
}
ALL_TIERS = [8, 16, 32, 64, 128, 256]
SLOT_GB = float(os.environ.get("SLOT_GB", "12"))
HOST_GB = float(os.environ.get("HOST_GB", "64"))
MAX_LORAS_CAP = 64
PAGED_MAX_LORAS = int(os.environ.get("PAGED_MAX_LORAS", "64"))
ENGINE_ARGS = "--max-model-len 4096 --max-num-seqs 256 --gpu-memory-utilization 0.85 --seed 0"
RF_COMPILATION = '{"cudagraph_specialize_lora": false}'


def adapter_bytes(d: dict, r: int) -> int:
    """bf16 bytes of one adapter at rank r on q,k,v,o,gate,up,down (sum of in + out per module)."""
    h, i, kv, L = d["h"], d["i"], d["kv"], d["L"]
    per_layer = (h + h) + (h + kv) * 2 + (h + h) + (h + i) * 2 + (i + h)
    return per_layer * L * r * 2


def sizes(key: str, n: int, r_max: int, tiers: list[int]) -> dict:
    d = MODELS[key]["dims"]
    full = adapter_bytes(d, r_max)
    cap = min(MAX_LORAS_CAP, 2 ** int(math.log2(max(1, SLOT_GB * 1e9 // full))))
    m = max(1, min(n, cap))
    m_tier = max(1, min(n * len(tiers), cap))   # stock-tier: every (adapter, tier) copy is its own adapter
    host_full = int(min(n, max(m, HOST_GB * 1e9 // full)))
    mean_tier = sum(adapter_bytes(d, t) for t in tiers) / len(tiers)
    host_tier = int(min(n * len(tiers), max(m_tier, HOST_GB * 1e9 // mean_tier)))
    page = adapter_bytes(d, 16)          # one 16-row whole-model page
    return dict(full_bytes=full, max_loras=m, max_loras_tier=m_tier, host_full=host_full, host_tier=host_tier, page_bytes=page,
                slot_gb=m * full / 1e9, fit_frames=n * (r_max // 16), eq_frames=m * (r_max // 16))


def paths(key: str, r_max: int, tiers: list[int]) -> tuple[str, dict]:
    root = Path(os.environ["RF_ADAPTERS"]) / "synthetic_r256" / MODELS[key]["ad"]
    full = root / ("matryoshka-0" if r_max == 256 else f"matryoshka-0-r{r_max}")
    tier = {t: str(full if t == r_max else root / f"matryoshka-0-r{t}") for t in tiers}
    for p in [full, *tier.values()]:
        assert (Path(p) / "adapter_config.json").exists(), p
    return str(full), tier


def system_spec(name: str, key: str, n: int, r_max: int, tiers: list[int], paged_kernel: str) -> dict:
    sz = sizes(key, n, r_max, tiers)
    full, tier = paths(key, r_max, tiers)
    lora = ["--enable-lora", "--max-lora-rank", str(r_max)]
    if name == "base":
        return dict(env={"RANKFUSE_VLLM": "0"}, args=[], rank_mode="base", sizes=sz)
    if name == "stock-tier":
        mods = [f"matryoshka-{a}-r{t}={tier[t]}" for a in range(n) for t in tiers]
        return dict(env={"RANKFUSE_VLLM": "0"}, rank_mode="tier-copies", sizes=sz,
                    args=lora + ["--max-loras", str(sz["max_loras_tier"]), "--max-cpu-loras", str(sz["host_tier"]),
                                 "--lora-modules", *mods])
    mods = [f"matryoshka-{a}={full}" for a in range(n)]
    if name == "stock-full":
        return dict(env={"RANKFUSE_VLLM": "0"}, rank_mode="adapter", sizes=sz,
                    args=lora + ["--max-loras", str(sz["max_loras"]), "--max-cpu-loras", str(sz["host_full"]),
                                 "--lora-modules", *mods])
    rf = {"RANKFUSE_VLLM": "1", "RANKFUSE_MULTI": "1"}
    comp = ["--compilation-config", RF_COMPILATION]
    if name in ("rf1", "rf2"):
        k = {"rf1": "rf1_ma", "rf2": "rf2_ma_splitk"}[name]
        return dict(env=rf | {"RANKFUSE_MULTI_KERNEL": k}, rank_mode="xargs", sizes=sz,
                    args=lora + ["--max-loras", str(sz["max_loras"]), "--max-cpu-loras", str(sz["host_full"]),
                                 *comp, "--lora-modules", *mods])
    if name.startswith("paged-"):
        frames = {"paged-fit": sz["fit_frames"], "paged-eq": sz["eq_frames"],
                  "paged-small": max(r_max // 16 + 2, sz["eq_frames"] // 4)}[name]
        ml = min(n, PAGED_MAX_LORAS)
        return dict(env=rf | {"RANKFUSE_PAGING": "1", "RANKFUSE_PAGE_FRAMES": str(frames),
                              "RANKFUSE_MULTI_KERNEL": paged_kernel},
                    rank_mode="xargs", sizes=sz | dict(frames=frames, pool_gb=frames * sz["page_bytes"] / 1e9),
                    args=lora + ["--max-loras", str(ml), "--max-cpu-loras", str(max(ml, sz["host_full"])),
                                 *comp, "--lora-modules", *mods])
    raise ValueError(f"unknown system {name!r}")


def make_trace(path: Path, name: str, n_adapters: int, tiers: list[int], r_max: int, n_req: int, seed: int) -> str:
    pop, mix = name.split("_")
    zipf = {"uni": 0.0, "zipf1": 1.0, "zipf12": 1.2}[pop]
    rank = {"uniform": "uniform:" + ",".join(map(str, tiers)),
            "skewlow": "skewed:1:" + ",".join(map(str, tiers)),
            "allmax": f"fixed:{r_max}"}[mix]
    out = path / f"{name}.jsonl"
    GT.main(["--out", str(out), "--n", str(n_req), "--seed", str(seed), "--arrival", "poisson",
             "--adapters", str(n_adapters), "--zipf", str(zipf), "--rank", rank])
    return str(out)


def read_stats(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def diff(a, b):
    if isinstance(b, dict):
        return {k: diff((a or {}).get(k) if isinstance(a, dict) else None, v) for k, v in b.items()}
    if isinstance(b, (int, float)) and not isinstance(b, bool) and isinstance(a, (int, float)):
        return b - a
    return b


def gpu_mem_used() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0])
    except Exception:  # noqa: BLE001
        return None


def parse_rf_log(text: str) -> dict:
    import re
    out = {}
    m = re.findall(r"RankFuse paging: pool of (\d+) frames \+ 1 zero frame, ([0-9.]+) MB per page \(([0-9.]+) GB\)", text)
    if m:
        out["pool_frames"], out["page_mb"], out["pool_gb"] = int(m[-1][0]), float(m[-1][1]), float(m[-1][2])
    out["rf_multi"] = "RankFuse multi-adapter plugin active" in text
    m = re.findall(r"RankFuse multi-adapter plugin active \(RANKFUSE_MULTI=1, paging=(\w+), kernel=(\w+)\)", text)
    if m:
        out["paging"], out["kernel"] = m[-1][0] == "True", m[-1][1]
    return out


def run_system(a, name: str, traces: dict, out: Path, local: Path) -> None:
    tiers = [t for t in ALL_TIERS if t <= a.r_max]
    spec = system_spec(name, a.model, a.n_adapters, a.r_max, tiers, a.paged_kernel)
    tagbase = f"{a.model}_R{a.r_max}_N{a.n_adapters}_{name}" + (f"_run{a.run}" if a.run else "")
    stats_file = local / f"{tagbase}.stats.json"
    spec["env"]["RANKFUSE_STATS_FILE"] = str(stats_file)
    log_path = local / f"{tagbase}.server.log"
    port = free_port()
    t0 = time.time()
    proc = start_server(spec, MODELS[a.model]["model"], ENGINE_ARGS.split(), port, log_path)
    url = f"http://127.0.0.1:{port}"
    try:
        try:
            asyncio.run(C.wait_ready(url, a.startup_timeout))
        except TimeoutError:
            print(f"[{tagbase}] server not ready; log tail:\n" + log_path.read_text(errors="replace")[-3000:], flush=True)
            return
        if proc.poll() is not None:
            print(f"[{tagbase}] server exited; log tail:\n" + log_path.read_text(errors="replace")[-3000:], flush=True)
            return
        text = log_path.read_text(errors="replace")
        mem = MEM.parse_vllm_log(log_path) | parse_rf_log(text) | dict(
            system=name, tag=tagbase, model=a.model, r_max=a.r_max, n_adapters=a.n_adapters, startup_s=time.time() - t0,
            gpu_mem_used_mib=gpu_mem_used(), env=spec["env"], sizes=spec["sizes"],
            server_args=[x for x in spec["args"] if not x.startswith("matryoshka-")],
            n_lora_modules=sum(1 for x in spec["args"] if x.startswith("matryoshka-")), engine_args=ENGINE_ARGS)
        if spec["env"].get("RANKFUSE_VLLM") == "1" and not (mem["rf_multi"] and mem["rankfuse_frontend"]):
            print(f"[{tagbase}] RankFuse multi plugin / front end not active", flush=True)
            mem["error"] = "plugin not active"
        with open(out / "memory.jsonl", "a") as f:
            f.write(json.dumps(mem) + "\n")
        print(f"[{tagbase}] ready in {mem['startup_s']:.0f} s: KV {mem.get('kv_tokens')} tokens, "
              f"{mem.get('kv_avail_gib')} GiB; pool {mem.get('pool_gb')} GB; gpu used {mem['gpu_mem_used_mib']} MiB", flush=True)
        if "error" in mem:
            return
        for tname, tpath in traces.items():
            tag = f"{tagbase}__{tname}"
            first = True
            for rate in a.rates:
                time.sleep(2.0)  # let the stats thread write the idle state
                s0 = read_stats(stats_file)
                cargs = ["--base-url", url, "--trace", tpath, "--rank-mode", spec["rank_mode"],
                         "--rates", str(rate), "--out", str(local / "runs"), "--tag", tag,
                         "--max-duration", str(a.max_duration), "--min-requests", str(a.min_requests),
                         "--max-requests", str(a.max_requests), "--drain-timeout", str(a.drain_timeout),
                         "--warmup", str(a.warmup if first else 0), "--warmup-concurrency", "32",
                         "--notes", json.dumps(dict(system=name, model=a.model, r_max=a.r_max, n=a.n_adapters,
                                                    trace=tname, run=a.run))]
                if a.ttft_slos:
                    cargs += ["--ttft-slos", *map(str, a.ttft_slos)]
                if a.tpot_slos:
                    cargs += ["--tpot-slos", *map(str, a.tpot_slos)]
                summ = C.run(C.parser().parse_args(cargs))
                first = False
                time.sleep(2.0)
                s1 = read_stats(stats_file)
                st = dict(tag=tag, rate=rate, system=name, model=a.model, r_max=a.r_max, n=a.n_adapters, trace=tname,
                          run=a.run, delta=diff(s0, s1) if s1 else None, end=s1)
                with open(out / "stats.jsonl", "a") as f:
                    f.write(json.dumps(st) + "\n")
                s = summ[-1]
                s.update(system=name, model=a.model, r_max=a.r_max, n_adapters=a.n_adapters, trace_name=tname, run=a.run)
                with open(out / "summary.jsonl", "a") as f:
                    f.write(json.dumps(s) + "\n")
                if proc.poll() is not None:
                    print(f"[{tag}] server died at rate {rate}", flush=True)
                    return
                if C._saturated(s, rate):
                    print(f"[{tag}] saturated at rate {rate:g}", flush=True)
                    break
    finally:
        stop_server(proc)
        print(f"[{tagbase}] done in {time.time() - t0:.0f} s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--r-max", type=int, required=True)
    p.add_argument("--n-adapters", type=int, required=True)
    p.add_argument("--systems", nargs="+", required=True)
    p.add_argument("--traces", nargs="+", default=["zipf1_uniform", "zipf1_skewlow", "zipf1_allmax", "uni_uniform"])
    p.add_argument("--rates", type=float, nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--local", default=None, help="node-local dir for traces, per-request files, server logs")
    p.add_argument("--n-requests", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", type=int, default=0, help="repeat index (0 = first run)")
    p.add_argument("--paged-kernel", default="rf1_ma")
    p.add_argument("--max-duration", type=float, default=60)
    p.add_argument("--min-requests", type=int, default=200)
    p.add_argument("--max-requests", type=int, default=1500)
    p.add_argument("--drain-timeout", type=float, default=300)
    p.add_argument("--warmup", type=int, default=96)
    p.add_argument("--startup-timeout", type=float, default=1800)
    p.add_argument("--ttft-slos", type=float, nargs="*", default=None)
    p.add_argument("--tpot-slos", type=float, nargs="*", default=None)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    local = Path(a.local or out)
    (local / "runs").mkdir(parents=True, exist_ok=True)
    tiers = [t for t in ALL_TIERS if t <= a.r_max]
    traces = {t: make_trace(local, t, a.n_adapters, tiers, a.r_max, a.n_requests, a.seed) for t in a.traces}
    for name in a.systems:
        if name == "paged-fit":
            sz = sizes(a.model, a.n_adapters, a.r_max, tiers)
            if sz["fit_frames"] * sz["page_bytes"] > float(os.environ.get("FIT_MAX_GB", "24")) * 1e9:
                print(f"[paged-fit] N={a.n_adapters} at r_max {a.r_max} needs "
                      f"{sz['fit_frames'] * sz['page_bytes'] / 1e9:.1f} GB > FIT_MAX_GB: skipped", flush=True)
                continue
        run_system(a, name, traces if name != "base" else dict([next(iter(traces.items()))]), out, local)


if __name__ == "__main__":
    main()
