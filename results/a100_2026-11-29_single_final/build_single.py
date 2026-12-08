"""Tables for the single-adapter rerun on the final kernels (raw/*.csv). Writes tables/T*.{md,csv} and TABLES.md.

    python3 build_single.py

Medians over seeds 0-2 per workload; speedup = time(baseline)/time(impl); gmean [batches < 0.95x / batches].
T1-T3 compare with ../a100_2026-11-15/raw_medians.csv (same configs, afc6600 + tuned table).
"""

from __future__ import annotations

import os
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("RF_OUT", HERE))  # reproduce/ points this at a fresh run's folder
RAW, TABLES = OUT / "raw", OUT / "tables"
SLOW = 0.95
NOV = ["rf1_fused", "rf2_segment", "rf2_index", "rf2_ranges", "rf2_ranges_seq", "rf2_bucketed", "rf2_bucketed_tuned", "b1_padded"]
SHAPE_IMPLS = ["rf1_fused", "rf2_ranges", "rf2_index", "rf2_segment", "rf2_bucketed_tuned"]
SHAPE_BASES = ["b1_padded", "b3_vllm", "b4_slora_copies", "b4_slora_shared"]
SHAPES = ["q7_o", "kv7", "gate_up7", "down7", "l8_q_o", "l8_k_v", "l8_gate_up", "l8_down"]
DISTS = ["uniform", "skew_low", "low_frac_90", "all_max"]


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def cell(xs):
    return f"{gm(xs):.2f} [{sum(x < SLOW for x in xs)}/{len(xs)}]" if xs else "-"


def write(name, title, note, header, body, parts):
    TABLES.mkdir(exist_ok=True)
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        csv.writer(f).writerows([header] + body)
    md = [f"### {title}", "", note, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n")
    parts.append("\n".join(md) + "\n")


def medians(files, key):
    acc = defaultdict(list)
    for f in files:
        for r in csv.DictReader(f.open()):
            # RF_ANY_GPU=1 (set by reproduce/ on other GPUs) accepts rows from any GPU
            assert (r["gpu"] == "NVIDIA A100 80GB PCIe" or os.environ.get("RF_ANY_GPU") == "1") and r["median_us"] not in ("", "nan"), (f, r)
            acc[key(r)].append(float(r["median_us"]))
    return {k: statistics.median(v) for k, v in acc.items()}


NKEY = lambda r: (r["impl"], r["r_max"], r["dist"], r["num_requests"], r["tokens_per_request"], r["request_order"])  # noqa: E731


def nov15(tuned):
    """keys carry the sweep name as the last element: rf2_ideal and rf2_skew share some workloads, and 15 Nov counted both."""
    out = {}
    for c in ("rf2_ideal", "rf2_skew"):
        out.update({k + (c,): v for k, v in medians([RAW / f"{c}-t{tuned}.csv"], NKEY).items()})
    return out


def main() -> None:
    parts = []
    old = {}
    for r in csv.DictReader((HERE.parent / "a100_2026-11-15" / "raw_medians.csv").open()):
        for impl in NOV:
            v = r.get(f"{impl}_us")
            if v:
                old[(impl, r["r_max"], r["dist"], r["num_requests"], r["tokens_per_request"], r["request_order"], r["sweep"])] = float(v)
    keys = {k[1:] for k in old}
    t1, t0 = nov15(1), nov15(0)
    ph = lambda k: "decode" if k[3] == "1" else "prefill"  # noqa: E731  (k without impl)

    # T1 drift vs 15 Nov
    body = []
    for impl in NOV:
        for R in ("64", "128", "256"):
            xs = [t1[(impl, *k)] / old[(impl, *k)] for k in keys if k[0] == R and (impl, *k) in t1 and (impl, *k) in old]
            body.append([impl, R, f"{gm(xs):.3f}", f"{min(xs):.2f}-{max(xs):.2f}" if xs else "-", len(xs)])
    write("T1_drift_vs_nov15", "T1. Time now / time on 15 Nov (same workloads, tuned table on)",
          "Median over seeds per workload; gmean of new/old (< 1 = faster now). B1 is the drift control.",
          ["impl", "r_max", "new/old gmean", "range", "workloads"], body, parts)

    # T2 the 15 Nov headline, rerun
    def hl(idx, a, b, R, p, order):
        return [idx[(b, *k)] / idx[(a, *k)] for k in keys
                if k[0] == R and ph(k) == p and k[4] == order and (a, *k) in idx and (b, *k) in idx]
    body = []
    for R in ("64", "128", "256"):
        for p in ("prefill", "decode"):
            body.append([R, p, cell(hl(t1, "rf2_ranges", "b1_padded", R, p, "sorted")),
                         cell(hl(old, "rf2_ranges", "b1_padded", R, p, "sorted")),
                         cell(hl(t1, "rf2_ranges", "rf1_fused", R, p, "sorted")),
                         cell(hl(t1, "rf1_fused", "b1_padded", R, p, "sorted")),
                         cell(hl(t1, "rf2_bucketed_tuned", "b1_padded", R, p, "sorted")),
                         cell(hl(t1, "rf2_segment", "b1_padded", R, p, "sorted")),
                         cell(hl(t1, "rf2_index", "b1_padded", R, p, "random"))])
    allr = lambda idx: [idx[("b1_padded", *k)] / idx[("rf2_ranges", *k)] for k in keys  # noqa: E731
                        if k[4] == "sorted" and ("rf2_ranges", *k) in idx]
    body.append(["all", "all", cell(allr(t1)), cell(allr(old)), "", "", "", "", ""])
    write("T2_nov15_headline", "T2. 15 Nov headline rerun (4096x4096, tuned table on): speedup gmean [< 0.95x / workloads]",
          "rf2_ranges, segment and bucketed on rank-sorted batches, rf2_index on random order, as on 15 Nov.",
          ["r_max", "phase", "rf2_ranges vs B1", "same, 15 Nov", "rf2_ranges vs RF1", "RF1 vs B1",
           "rf2_bucketed_tuned vs B1", "rf2_segment vs B1", "rf2_index (random) vs B1"], body, parts)

    # T3 tuned table on vs off
    body = []
    for impl in NOV:
        for R in ("64", "128", "256"):
            xs = [t0[(impl, *k)] / t1[(impl, *k)] for k in keys if k[0] == R and (impl, *k) in t1 and (impl, *k) in t0]
            body.append([impl, R, cell(xs)])
    write("T3_tuned_vs_untuned", "T3. Tuned table on vs off (RANKFUSE_TUNED=0): time(off)/time(on)",
          "> 1 means the tuned table helps. gmean [workloads where on is < 0.95x of off / workloads].",
          ["impl", "r_max", "off/on"], body, parts)

    # T4-T6 model shapes
    files = sorted(f for f in RAW.glob("single_shapes_r*-t1.csv"))
    SK = lambda r: (r["impl"], r["r_max"], r["shape"], r["dist"], r["num_requests"], r["tokens_per_request"], r["request_order"])  # noqa: E731
    sh = medians(files, SK)
    rest = RAW / "single_shapes_r256-t1-rest.csv"  # job 7418267 OOM'd in its last cell: rerun it whole in a fresh process
    if rest.exists():
        rsh = medians([rest], SK)
        sh = {k: v for k, v in sh.items() if not (k[1] == "256" and k[3] == "low_frac_90" and k[5] == "256")}
        sh.update(rsh)
    skeys = {k[1:] for k in sh}
    rmaxes = sorted({k[0] for k in skeys}, key=int)
    sph = lambda k: "decode" if k[4] == "1" else "prefill"  # noqa: E731

    def sp(base, impl, where):
        order = "random" if impl in ("rf1_fused", "rf2_index") else "sorted"
        return [sh[(base, *k)] / sh[(impl, *k)] for k in skeys
                if k[5] == order and where(k) and (impl, *k) in sh and (base, *k) in sh]

    body = []
    for R in rmaxes:
        for p in ("decode", "prefill"):
            for impl in SHAPE_IMPLS:
                body.append([R, p, impl] + [cell(sp(b, impl, lambda k: k[0] == R and sph(k) == p and k[2] != "all_max"))
                                            for b in SHAPE_BASES])
    write("T4_shapes_headline", "T4. Model shapes (Qwen2.5-7B, Llama-3.1-8B): speedup vs baselines, mixed-rank batches",
          "8 shapes x dists uniform/skew_low/low_frac_90 x batches (decode 1/8/32/128/256, prefill 16x128/32x256), "
          "medians over 3 seeds. rf1_fused and rf2_index on random order, the others on rank-sorted order (baselines "
          "in the same order). all_max is in T6.", ["r_max", "phase", "impl"] + [f"vs {b}" for b in SHAPE_BASES], body, parts)

    body = []
    for R in rmaxes:
        for s in SHAPES:
            for p in ("decode", "prefill"):
                body.append([R, s, p] + [cell(sp(b, "rf2_ranges", lambda k: k[0] == R and k[1] == s and sph(k) == p
                                                  and k[2] != "all_max")) for b in SHAPE_BASES])
    write("T5_shapes_by_shape", "T5. rf2_ranges (sorted) by shape, mixed-rank batches",
          "gmean [< 0.95x / workloads] over 3 dists x batches.", ["r_max", "shape", "phase"] + [f"vs {b}" for b in SHAPE_BASES],
          body, parts)

    body = []
    for R in rmaxes:
        for d in DISTS:
            for p in ("decode", "prefill"):
                body.append([R, d, p] + [cell(sp(b, "rf2_ranges", lambda k: k[0] == R and k[2] == d and sph(k) == p))
                                         for b in SHAPE_BASES] + [cell(sp("b1_padded", "rf1_fused", lambda k: k[0] == R and k[2] == d and sph(k) == p))])
    write("T6_shapes_by_dist", "T6. rf2_ranges (sorted) by rank distribution, incl. all_max (every token at r_max)",
          "gmean [< 0.95x / workloads] over 8 shapes x batches.",
          ["r_max", "dist", "phase"] + [f"vs {b}" for b in SHAPE_BASES] + ["rf1_fused vs b1_padded"], body, parts)

    body = []
    for R in rmaxes:
        for lab, (n, t) in {"decode-1": ("1", "1"), "decode-8": ("8", "1"), "decode-32": ("32", "1"), "decode-128": ("128", "1"),
                            "decode-256": ("256", "1"), "prefill-2048": ("16", "128"), "prefill-8192": ("32", "256")}.items():
            body.append([R, lab] + [cell(sp(b, "rf2_ranges", lambda k: k[0] == R and k[3] == n and k[4] == t and k[2] != "all_max"))
                                    for b in SHAPE_BASES])
    write("T7_shapes_by_tokens", "T7. rf2_ranges (sorted) by token count, mixed-rank batches",
          "gmean [< 0.95x / workloads] over 8 shapes x 3 dists.", ["r_max", "tokens"] + [f"vs {b}" for b in SHAPE_BASES], body, parts)

    # T8 host/prepare costs
    acc = defaultdict(list)
    for f in sorted(RAW.glob("single_shapes_r*-t1-prepare.csv")):
        for r in csv.DictReader(f.open()):
            if not r["wall_us"]:
                continue
            acc[(r["r_max"], r["item"], "decode" if r["tokens_per_request"] == "1" else "prefill")].append(float(r["wall_us"]))
    body = [[R, item, p, f"{statistics.median(v):.1f}", f"{max(v):.1f}", len(v)] for (R, item, p), v in sorted(acc.items())]
    write("T8_prepare", "T8. Per-batch preparation cost on the host (wall us)",
          "prepare:<impl> = the impl's prepare() call; sort/rangeplan = host-side scheduling the sorted path needs.",
          ["r_max", "item", "phase", "median us", "max us", "batches"], body, parts)

    (OUT / "TABLES.md").write_text("# Single-adapter rerun tables (built by build_single.py)\n\n" + "\n".join(parts))
    print("wrote", OUT / "TABLES.md", "shape r_max:", rmaxes)


if __name__ == "__main__":
    main()
