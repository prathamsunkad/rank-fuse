"""Standard multi-LoRA serving benchmark (S-LoRA style): N adapters, each with ONE fixed rank.

    python bench/e2e_multi/run_standard.py --model q7 --n-adapters 500 --ranks 8 16 32 64 \
        --systems stock paged-rf1 paged-rf2 fit-rf1 --alphas 0.5 1.0 1.5 --rates 1 2 4 8 --out <dir> --local <dir>

No per-request rank: every request runs its adapter at the adapter's own rank (RankFuse: rank
absent -> full adapter; stock: the adapter itself). Adapter a has rank RANKS[rng(a)] (a fixed RNG,
the same for every seed, system and alpha). Each logical adapter `matryoshka-{a}` is backed by the
existing synthetic adapter's rank-r copy ($RF_ADAPTERS/synthetic_r256/<model>/matryoshka-0-r{r}),
so no files are written; vLLM still gives every name its own id, CPU-cache entry, slot / pages.

Systems (vLLM 0.32, one GPU, the run_multi.py engine flags):
    stock      stock vLLM LoRA: max_lora_rank = max(ranks) (every slot padded to it), M slots
               (max_loras, run_multi.sizes rule: pow2 floor of SLOT_GB / slot bytes, <= 64),
               max_cpu_loras = N (all adapters fit in the CPU cache)
    paged-rf1  RankFuse multi + prefix paging, kernel rf1_ma; pool = stock's slot memory
               (M x max rank, in 16-row pages); each adapter takes ceil(r / 16) pages
    paged-rf2  the same with rf2_ma_splitk
    fit-rf1 / fit-rf2   the same with a pool that holds every adapter (control; skipped above FIT_MAX_GB)
max_cpu_loras = N on every system (the host holds every adapter; RankFuse: pinned host pages).

Traffic: Poisson (unit-rate trace, gen_trace.py), Zipf(alpha) popularity over N, e2e default lengths.
Per point: summary.jsonl, stats.jsonl (serve_stats counters: disk / slot load counts and seconds,
page loads, evictions, bytes, deferrals), memory.jsonl per server, as run_multi.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np

import run_multi as RM
from run_multi import C, GT, MEM, MODELS, free_port, start_server, stop_server

RANK_SEED = 12345


def adapter_ranks(n: int, ranks: list[int]) -> list[int]:
    rng = np.random.default_rng(RANK_SEED)
    return [int(ranks[k]) for k in rng.integers(0, len(ranks), n)]


def spec(name: str, key: str, n: int, ranks: list[int]) -> dict:
    rmax = max(ranks)
    rk = adapter_ranks(n, ranks)
    root = Path(os.environ["RF_ADAPTERS"]) / "synthetic_r256" / MODELS[key]["ad"]
    path = {r: str(root / (f"matryoshka-0-r{r}" if r < 256 else "matryoshka-0")) for r in set(rk)}
    for p in path.values():
        assert (Path(p) / "adapter_config.json").exists(), p
    mods = [f"matryoshka-{a}={path[r]}" for a, r in enumerate(rk)]
    sz = RM.sizes(key, n, rmax, [rmax])
    m = sz["max_loras"]
    pages = [-(-r // 16) for r in rk]
    sz.update(adapter_rank_counts={str(r): rk.count(r) for r in sorted(set(rk))}, total_pages=sum(pages),
              eq_frames=m * (rmax // 16))
    lora = ["--enable-lora", "--max-lora-rank", str(rmax)]
    if name == "stock":
        return dict(env={"RANKFUSE_VLLM": "0"}, sizes=sz,
                    args=lora + ["--max-loras", str(m), "--max-cpu-loras", str(n), "--lora-modules", *mods])
    kind, k = name.split("-")
    frames = {"paged": sz["eq_frames"], "fit": sz["total_pages"]}[kind]
    ml = min(n, RM.PAGED_MAX_LORAS)
    return dict(env={"RANKFUSE_VLLM": "1", "RANKFUSE_MULTI": "1", "RANKFUSE_PAGING": "1",
                     "RANKFUSE_PAGE_FRAMES": str(frames),
                     "RANKFUSE_MULTI_KERNEL": {"rf1": "rf1_ma", "rf2": "rf2_ma_splitk"}[k]},
                sizes=sz | dict(frames=frames, pool_gb=frames * sz["page_bytes"] / 1e9),
                args=lora + ["--max-loras", str(ml), "--max-cpu-loras", str(max(n, ml)),
                             "--compilation-config", RM.RF_COMPILATION, "--lora-modules", *mods])


def run_system(a, name, traces, out: Path, local: Path) -> None:
    sp = spec(name, a.model, a.n_adapters, a.ranks)
    if name.startswith("fit-") and sp["sizes"]["pool_gb"] > float(os.environ.get("FIT_MAX_GB", "24")):
        print(f"[{name}] N={a.n_adapters}: all adapters need {sp['sizes']['pool_gb']:.1f} GB > FIT_MAX_GB: skipped", flush=True)
        return
    rtag = "r" + "-".join(map(str, a.ranks))
    tagbase = f"std_{a.model}_{rtag}_N{a.n_adapters}_{name}_s{a.seed}"
    stats_file = local / f"{tagbase}.stats.json"
    sp["env"]["RANKFUSE_STATS_FILE"] = str(stats_file)
    log_path = local / f"{tagbase}.server.log"
    port = free_port()
    t0 = time.time()
    proc = start_server(sp, MODELS[a.model]["model"], RM.ENGINE_ARGS.split(), port, log_path)
    url = f"http://127.0.0.1:{port}"
    common = dict(model=a.model, ranks=a.ranks, n_adapters=a.n_adapters, system=name, seed=a.seed)
    try:
        try:
            asyncio.run(C.wait_ready(url, a.startup_timeout))
        except TimeoutError:
            print(f"[{tagbase}] not ready:\n" + log_path.read_text(errors="replace")[-3000:], flush=True)
            return
        if proc.poll() is not None:
            print(f"[{tagbase}] exited:\n" + log_path.read_text(errors="replace")[-3000:], flush=True)
            return
        mem = MEM.parse_vllm_log(log_path) | RM.parse_rf_log(log_path.read_text(errors="replace")) | common | dict(
            tag=tagbase, startup_s=time.time() - t0, gpu_mem_used_mib=RM.gpu_mem_used(), env=sp["env"],
            sizes=sp["sizes"], server_args=[x for x in sp["args"] if not x.startswith("matryoshka-")])
        with open(out / "memory.jsonl", "a") as f:
            f.write(json.dumps(mem) + "\n")
        print(f"[{tagbase}] ready in {mem['startup_s']:.0f} s: KV {mem.get('kv_tokens')} tokens; pool {mem.get('pool_gb')} GB", flush=True)
        for alpha, tpath in traces.items():
            tag = f"{tagbase}__a{alpha:g}"
            first = True
            for rate in a.rates:
                time.sleep(2.0)
                s0 = RM.read_stats(stats_file)
                cargs = ["--base-url", url, "--trace", tpath, "--rank-mode", "adapter", "--rates", str(rate),
                         "--out", str(local / "runs"), "--tag", tag, "--max-duration", str(a.max_duration),
                         "--min-requests", str(a.min_requests), "--max-requests", str(a.max_requests),
                         "--drain-timeout", str(a.drain_timeout), "--warmup", str(a.warmup if first else 0),
                         "--warmup-concurrency", "32"]
                summ = C.run(C.parser().parse_args(cargs))
                first = False
                time.sleep(2.0)
                s1 = RM.read_stats(stats_file)
                with open(out / "stats.jsonl", "a") as f:
                    f.write(json.dumps(dict(tag=tag, rate=rate, alpha=alpha, **common,
                                            delta=RM.diff(s0, s1) if s1 else None, end=s1)) + "\n")
                s = summ[-1]
                s.update(common, alpha=alpha)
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
    p.add_argument("--n-adapters", type=int, required=True)
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--systems", nargs="+", required=True)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    p.add_argument("--rates", type=float, nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--local", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-requests", type=int, default=3000)
    p.add_argument("--max-duration", type=float, default=40)
    p.add_argument("--min-requests", type=int, default=150)
    p.add_argument("--max-requests", type=int, default=1500)
    p.add_argument("--drain-timeout", type=float, default=300)
    p.add_argument("--warmup", type=int, default=64)
    p.add_argument("--startup-timeout", type=float, default=1800)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    local = Path(a.local or out)
    (local / "runs").mkdir(parents=True, exist_ok=True)
    traces = {}
    for al in a.alphas:
        tp = local / f"a{al:g}_s{a.seed}.jsonl"
        GT.main(["--out", str(tp), "--n", str(a.n_requests), "--seed", str(a.seed), "--arrival", "poisson",
                 "--adapters", str(a.n_adapters), "--zipf", str(al), "--rank", "none"])
        traces[al] = str(tp)
    for name in a.systems:
        run_system(a, name, traces, out, local)


if __name__ == "__main__":
    main()
