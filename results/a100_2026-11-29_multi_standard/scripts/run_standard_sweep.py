"""Standard multi-LoRA kernel benchmark (S-LoRA / Punica style): every adapter has ONE fixed rank.

    python results/a100_2026-11-29_multi_standard/scripts/run_standard_sweep.py CONFIG --out RAW.jsonl

No per-request rank and no Matryoshka: each token's rank is its adapter's rank. Rank configurations
(config `rank_cfgs`):

    fixed_<R>         every adapter at rank R
    mixed_<a>_<b>..   each adapter's rank drawn uniformly from {a, b, ...} (seeded per adapter), as S-LoRA

Batch-to-adapter distributions (config `dists`), Punica's four, for a batch of n requests:

    distinct   request i -> adapter i (n adapters, one request each)
    uniform    ceil(sqrt(n)) adapters, requests assigned round-robin (equal counts), order shuffled
    skewed     n-adapter pool, adapter of each request ~ Zipf(alpha = 1.5)
    identical  every request -> adapter 0

Weights: one pool of `pool_adapters` (256) adapters per (seed, shape, rank config), reused across token
counts and distributions (as `order: weights` in bench/run_multi_sweep.py). Storage width:

    RankFuse (rf1_ma, rf2_ma_splitk) reads the pool at r_store = max rank rounded up to 16 (its page
    size); rows past each token's rank are masked, so fixed_8 reads 8 rows.
    Baselines see the pool at exactly r_pool = the configuration's maximum rank (a dataclasses.replace
    view with A_dense/B_dense cut to r_pool rows): B3 pads to max_lora_rank = r_pool as vLLM does, B4
    shared expands at r_pool, B1 and B4 copies use each adapter's own rank. For fixed_8 the baselines
    therefore run at width 8, the way they would serve a rank-8 pool.

Timing and row format: bench/run_multi_sweep.py's time_graph / batch_stats (CUDA-graph replay, L2
flush, median of reps x replays), plus rank_cfg, punica_dist, r_pool and r_store. `num_adapters` in the
row is the number of distinct adapters the distribution can address (distinct: n, uniform: ceil(sqrt n),
skewed: n, identical: 1).
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from run_multi_sweep import batch_stats, git_sha, time_graph  # noqa: E402

from rankfuse.multi import DTYPES, MULTI_REGISTRY, MultiWorkload, load_all, make_weights  # noqa: E402

RANKFUSE = {"rf1_ma", "rf2_ma_splitk", "rf2_ma_widths", "rf2_ma_bucketed", "rf1_ma_legacy"}


def parse_rank_cfg(name: str) -> list[int]:
    kind, *vals = name.split("_")
    if kind == "fixed" and len(vals) == 1:
        return [int(vals[0])]
    if kind == "mixed" and vals:
        return [int(v) for v in vals]
    raise ValueError(f"rank config {name!r}: fixed_<R> or mixed_<a>_<b>...")


def adapter_ranks(cfg_name: str, n_pool: int, seed: int) -> list[int]:
    choices = parse_rank_cfg(cfg_name)
    if len(choices) == 1:
        return choices * n_pool
    gen = torch.Generator().manual_seed(seed + 11)
    return [choices[i] for i in torch.randint(len(choices), (n_pool,), generator=gen).tolist()]


def assign(dist: str, n: int, seed: int, n_pool: int) -> tuple[list[int], int]:
    """(adapter per request, number of adapters the distribution addresses)."""
    gen = torch.Generator().manual_seed(seed + 7)
    if dist == "distinct":
        if n > n_pool:
            raise ValueError(f"distinct needs {n} adapters, pool has {n_pool}")
        return list(range(n)), n
    if dist == "uniform":
        k = math.ceil(math.sqrt(n))
        ids = [i % k for i in range(n)]
        perm = torch.randperm(n, generator=gen).tolist()
        return [ids[p] for p in perm], k
    if dist == "skewed":
        k = min(n, n_pool)
        probs = 1.0 / torch.arange(1, k + 1, dtype=torch.float64) ** 1.5
        return torch.multinomial(probs, n, replacement=True, generator=gen).tolist(), k
    if dist == "identical":
        return [0] * n, 1
    raise ValueError(f"dist {dist!r}")


def baseline_view(W, r_pool: int):
    if r_pool == W.r_max:
        return W
    return dataclasses.replace(W, A_dense=W.A_dense[:, :, :r_pool].contiguous(),
                               B_dense=W.B_dense[:, :, :r_pool].contiguous(), r_max=r_pool, _cache={})


def run(cfg: dict, out_path: Path) -> None:
    load_all(include_slora=True)
    impls = cfg["impls"]
    warmup, reps, replays = cfg.get("warmup", 10), cfg.get("reps", 7), cfg.get("graph_replays", 20)
    flush_l2 = cfg.get("flush_l2", True)
    n_pool = cfg.get("pool_adapters", 256)
    dtype = cfg.get("dtype", "fp16")
    pages = cfg.get("pages", "shuffled")
    gname, sha = torch.cuda.get_device_name(), git_sha()
    combos = list(itertools.product(cfg["seeds"], cfg["shapes"], cfg["rank_cfgs"]))
    n_batches = len(combos) * len(cfg["tokens"]) * len(cfg["dists"])
    print(f"{n_batches} batches x {len(impls)} impls on {gname} -> {out_path}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as f:
        for seed, shape, rcfg in combos:
            h_in, h_out = cfg["shapes"][shape]
            ranks_of = adapter_ranks(rcfg, n_pool, seed)
            r_pool = max(parse_rank_cfg(rcfg))
            r_store = -(-r_pool // 16) * 16
            torch.cuda.empty_cache()
            w0 = MultiWorkload(1, 1, n_pool, h_in=h_in, h_out=h_out, r_max=r_store, dtype=dtype, seed=seed, pages=pages)
            W = make_weights(w0, "cuda")
            Wb = baseline_view(W, r_pool)
            for (label, (req, tpr)), dist in itertools.product(cfg["tokens"].items(), cfg["dists"]):
                adapters, n_addr = assign(dist, req, seed, n_pool)
                rk = [ranks_of[a] for a in adapters]
                gen = torch.Generator().manual_seed(seed + 1)
                x = torch.randn(req * tpr, h_in, generator=gen).to("cuda", DTYPES[dtype])
                rep = lambda v: torch.tensor(v, dtype=torch.int32).repeat_interleave(tpr).to("cuda")  # noqa: E731
                ta, tr = rep(adapters), rep(rk)
                stats = batch_stats(W, ta, tr)
                base = torch.randn(x.shape[0], h_out, device="cuda").to(x.dtype)
                out = base.clone()
                for name in impls:
                    Wi = W if name in RANKFUSE else Wb
                    impl = MULTI_REGISTRY[name]
                    why = impl.unsupported(Wi)
                    if why:
                        row = dict(impl=name, shape=shape, label=label, rank_cfg=rcfg, punica_dist=dist, seed=seed,
                                   unsupported=why)
                        f.write(json.dumps(row) + "\n")
                        continue
                    kw = impl.prepare(x, Wi, ta, tr) if impl.prepare else {}
                    fn = lambda: impl(x, Wi, ta, tr, out=out, add=True, **kw)  # noqa: E731
                    try:
                        times = time_graph(fn, warmup, reps, replays, flush_l2, reset=lambda: out.copy_(base))
                        err = None
                    except Exception as e:  # report and go on
                        torch.cuda.synchronize()
                        times, err = [float("nan")], f"{type(e).__name__}: {e}"[:300]
                    q = statistics.quantiles(times, n=10) if len(times) > 1 else [times[0]] * 9
                    row = dict(impl=name, gpu=gname, git_sha=sha, timing="graph", label=label,
                               phase="decode" if tpr == 1 else "prefill", shape=shape, h_in=h_in, h_out=h_out,
                               num_requests=req, tokens_per_request=tpr, num_tokens=req * tpr, rank_cfg=rcfg,
                               punica_dist=dist, num_adapters=n_addr, seed=seed, dtype=dtype, pages=pages,
                               r_pool=r_pool, r_store=r_store, **stats, median_us=statistics.median(times),
                               p20_us=q[1], p80_us=q[7], reps=reps, replays=replays, flush_l2=flush_l2, add=True,
                               error=err, time=datetime.now().isoformat(timespec="seconds"))
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"  {name:<16} {shape:<10} {label:<12} {rcfg:<14} {dist:<9} act={stats['active_adapters']:<4} "
                          f"{row['median_us']:9.1f} us" + (f"  ERROR {err}" if err else ""), flush=True)
                    kw = fn = None
            W = Wb = None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(yaml.safe_load(Path(a.config).read_text()), Path(a.out))


if __name__ == "__main__":
    main()
