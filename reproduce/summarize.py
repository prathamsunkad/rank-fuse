"""Speedup summary for a kernel sweep's raw output (bench/run_sweep.py and run_mixed_sweep.py CSV,
run_multi_sweep.py and run_standard_sweep.py JSON lines). Used by the quick mode of reproduce/*.sh.

    python reproduce/summarize.py <files...> --impls rf2_ranges,rf2_index --bases b1_padded,b3_vllm --by r_max,phase

For every workload (all identifying fields equal, impl aside) it takes base time / impl time, then
reports per group the geometric mean, min and max, and how many workloads the impl is more than 5%
slower in (speedup < 0.95), the same statistics as the paper's tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

# Fields that are measurements or run metadata, not part of what defines a workload.
NOT_KEY = {"impl", "impl_pass", "gpu", "git_sha", "timing", "median_us", "p20_us", "p80_us", "prepare_us",
           "roofline_strategy", "roofline_bytes", "roofline_flops", "roofline_us", "reps", "replays", "flush_l2",
           "add", "error", "time", "label_us", "batch_max_rank", "mean_rank", "r_pool", "r_store", "unsupported"}


def load(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        p = Path(p)
        if p.suffix == ".csv":
            rows += list(csv.DictReader(p.open()))
        else:
            rows += [json.loads(line) for line in p.open() if line.strip()]
    return rows


def phase(r: dict) -> str:
    if r.get("phase"):
        return str(r["phase"])
    return "decode" if str(r.get("tokens_per_request", "1")) == "1" else "prefill"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+")
    p.add_argument("--impls", required=True, help="comma-separated RankFuse implementations")
    p.add_argument("--bases", required=True, help="comma-separated baselines")
    p.add_argument("--by", default="r_max,phase", help="comma-separated grouping fields (phase is derived)")
    a = p.parse_args()
    impls, bases, by = a.impls.split(","), a.bases.split(","), a.by.split(",")

    times: dict[tuple, dict[str, float]] = defaultdict(dict)
    groups: dict[tuple, tuple] = {}
    for r in load(a.files):
        if str(r.get("impl_pass", "0")) not in ("0", "", "None") or r.get("error"):
            continue  # rf1_fused's second pass is a noise check; errored rows have no time
        try:
            us = float(r["median_us"])
        except (KeyError, TypeError, ValueError):  # unsupported rows have no median_us
            continue
        if not math.isfinite(us) or us <= 0:
            continue
        key = tuple(sorted((k, str(v)) for k, v in r.items() if k not in NOT_KEY))
        times[key][r["impl"]] = us
        groups[key] = tuple(phase(r) if f == "phase" else str(r.get(f, "")) for f in by)

    gpus = {r.get("gpu") for r in load(a.files[:1])}
    print(f"GPU: {', '.join(sorted(map(str, gpus)))}; speedup = time(baseline) / time(RankFuse), per workload")
    header = by + [f"{i} vs {b}" for i in impls for b in bases]
    out = defaultdict(lambda: defaultdict(list))
    for key, t in times.items():
        for i in impls:
            for b in bases:
                if i in t and b in t:
                    out[groups[key]][(i, b)].append(t[b] / t[i])
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for g in sorted(out, key=lambda g: tuple(int(x) if x.isdigit() else x for x in g)):
        cells = []
        for i in impls:
            for b in bases:
                xs = out[g][(i, b)]
                if not xs:
                    cells.append("-")
                    continue
                gm = math.exp(sum(map(math.log, xs)) / len(xs))
                slow = sum(x < 0.95 for x in xs)
                cells.append(f"{gm:.2f}x ({min(xs):.2f}-{max(xs):.2f}) [{slow}/{len(xs)} slower]")
        print("| " + " | ".join(list(g) + cells) + " |")


if __name__ == "__main__":
    main()
