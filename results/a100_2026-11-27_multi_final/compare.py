"""Final-kernel questions not covered by build_tables.py; writes tables/C*.md and COMPARE.md.

    python3 compare.py [V1_RAW_DIR]

V1_RAW_DIR defaults to ~/scratch/rankfuse/rank-fuse/results/a100_2026-11-23_multi_v1/raw (v1's raw/ is not in git).
Batch key = (r_max, seed, shape, label, adapters, popularity, rank mix); same seeds and grid as v1, so keys match.
Speedup = time(baseline) / time(impl). "slower" = speedup < 0.95x, as build_tables.py counts it.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "scratch/rankfuse/rank-fuse/results/a100_2026-11-23_multi_v1/raw"
TABLES = HERE / "tables"
RMAX = [64, 128, 256]
ADAPTERS = [1, 4, 16, 64, 256]
BASES = ["b3_multi", "b4_multi_copies", "b4_multi_shared", "b1_multi"]
OURS = ["rf1_ma", "rf2_ma_splitk"]
SLOW = 0.95  # as build_tables.py S1-S4


def load(d: Path) -> dict:
    idx = {}
    for p in sorted(d.glob("multi-a100-r*.jsonl")):
        with p.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                t = r["median_us"]
                if r.get("error") or t != t:
                    continue
                idx[(r["impl"], r["r_max"], r["seed"], r["shape"], r["label"], r["num_adapters"], r["popularity"],
                     r["dist"])] = (t, r["ideal_bytes"])
    return idx


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = (len(xs) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def pairs(idx, base, impl, where=lambda k: True):
    out = []
    for (name, *k), (t, _) in idx.items():
        if name == impl and where(k) and (base, *k) in idx:
            out.append((tuple(k), idx[(base, *k)][0] / t))
    return out


def summ(xs) -> list:
    if not xs:
        return ["-", "-", 0]
    return [f"{gm(xs):.2f}x ({min(xs):.2f}-{max(xs):.2f})", f"{sum(x < SLOW for x in xs)}/{len(xs)}", len(xs)]


def kstr(k):
    return f"r{k[0]} s{k[1]} {k[2]} {k[3]} N={k[4]} {k[5]} {k[6]}"


def write(name, title, note, header, body, parts):
    TABLES.mkdir(exist_ok=True)
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(body)
    md = [f"### {title}", "", note, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    text = "\n".join(md) + "\n"
    (TABLES / f"{name}.md").write_text(text)
    parts.append(text)


def main():
    fin = load(HERE / "raw")
    v1 = load(V1) if V1.is_dir() else {}
    parts = []
    phase = lambda k: "decode" if k[3].startswith("decode") else "prefill"

    # C1: headline per r_max x phase for rf1_ma and rf2_ma_splitk (final) with v1 rf1_ma alongside.
    body = []
    for R in RMAX:
        for ph in ("decode", "prefill"):
            for base in BASES:
                row = [R, ph, base]
                for src, impl in ((fin, "rf1_ma"), (fin, "rf2_ma_splitk"), (v1, "rf1_ma")):
                    xs = [x for k, x in pairs(src, base, impl, lambda k: k[0] == R and phase(k) == ph)]
                    s = summ(xs)
                    row += [s[0], s[1]]
                body.append(row)
    write("C1_headline", "C1. Speedup vs baselines: final rf1_ma, final rf2_ma_splitk, v1 rf1_ma (old Stage 2)",
          "time(baseline) / time(impl) on the same batch; geometric mean (min-max) over shapes x adapters x popularity x "
          "rank mix x tokens x 3 seeds. slower = batches where impl is > 5% slower than the baseline.",
          ["r_max", "phase", "baseline", "final rf1_ma", "slower", "final rf2_ma_splitk", "slower", "v1 rf1_ma", "slower"],
          body, parts)

    # C2: by adapter count
    body = []
    for R in RMAX:
        for ph in ("decode", "prefill"):
            for n in ADAPTERS:
                row = [R, ph, n]
                for base in BASES:
                    for impl in OURS:
                        xs = [x for k, x in pairs(fin, base, impl, lambda k: k[0] == R and phase(k) == ph and k[4] == n)]
                        s = summ(xs)
                        row.append(f"{s[0].split(' ')[0]} [{s[1]}]" if xs else "-")
                body.append(row)
    write("C2_by_adapters", "C2. Speedup by adapter count (final kernels)",
          "gmean speedup [batches > 5% slower / batches] for rf1_ma and rf2_ma_splitk vs each baseline.",
          ["r_max", "phase", "adapters"] + [f"{i} vs {b}" for b in BASES for i in OURS], body, parts)

    # C3: rf2_ma_splitk vs rf1_ma ratio distribution. ratio = time(rf2_ma_splitk) / time(rf1_ma); > 1 = splitk slower.
    body = []
    allr = []
    for R in RMAX:
        for ph in ("decode", "prefill", "all"):
            rs = [1 / x for k, x in pairs(fin, "rf1_ma", "rf2_ma_splitk",
                                           lambda k: k[0] == R and (ph == "all" or phase(k) == ph))]
            if ph == "all":
                allr += rs
            body.append([R, ph, len(rs), f"{q(rs, .05):.3f}", f"{q(rs, .5):.3f}", f"{q(rs, .95):.3f}", f"{max(rs):.3f}" if rs else "-",
                         sum(r > 1.05 for r in rs), sum(r > 1.10 for r in rs), sum(r < 1 / 1.05 for r in rs)])
    body.append(["all", "all", len(allr), f"{q(allr, .05):.3f}", f"{q(allr, .5):.3f}", f"{q(allr, .95):.3f}",
                 f"{max(allr):.3f}" if allr else "-", sum(r > 1.05 for r in allr), sum(r > 1.10 for r in allr),
                 sum(r < 1 / 1.05 for r in allr)])
    write("C3_splitk_over_rf1", "C3. time(rf2_ma_splitk) / time(rf1_ma), per batch (final kernels)",
          "> 1: rf2_ma_splitk slower. Counts: batches where splitk is > 5% / > 10% slower, and > 5% faster.",
          ["r_max", "phase", "batches", "p5", "p50", "p95", "max", "splitk >5% slower", ">10% slower", "splitk >5% faster"],
          body, parts)

    # C3b: by rank mix and tokens, where does splitk lose
    body = []
    grp = defaultdict(list)
    for k, x in pairs(fin, "rf1_ma", "rf2_ma_splitk"):
        grp[(k[0], k[6], k[3])].append(1 / x)
    for g in sorted(grp, key=lambda g: (g[0], g[1], g[2])):
        rs = grp[g]
        body.append([*g, len(rs), f"{gm(rs):.3f}", f"{q(rs, .95):.3f}", f"{max(rs):.3f}", sum(r > 1.05 for r in rs)])
    write("C3b_splitk_over_rf1_by_mix", "C3b. time(rf2_ma_splitk) / time(rf1_ma) by r_max x rank mix x tokens",
          "gmean, p95, max and count > 1.05 of the per-batch ratio.",
          ["r_max", "rank mix", "tokens", "batches", "gmean", "p95", "max", ">5% slower"], body, parts)

    # C4: worst 25 batches for splitk vs rf1_ma, with times
    worst = sorted(((1 / x, k) for k, x in pairs(fin, "rf1_ma", "rf2_ma_splitk")), reverse=True)[:25]
    body = [[f"{r:.3f}", kstr(k), f"{fin[('rf1_ma', *k)][0]:.1f}", f"{fin[('rf2_ma_splitk', *k)][0]:.1f}",
             f"{fin[('rf2_ma_widths', *k)][0]:.1f}" if ("rf2_ma_widths", *k) in fin else "-",
             f"{fin[('rf2_ma_bucketed', *k)][0]:.1f}" if ("rf2_ma_bucketed", *k) in fin else "-"] for r, k in worst]
    write("C4_splitk_worst", "C4. The 25 batches where rf2_ma_splitk is slowest relative to rf1_ma",
          "times in us (median of 7 x 20 graph replays).",
          ["splitk / rf1", "batch", "rf1_ma us", "rf2_ma_splitk us", "rf2_ma_widths us", "rf2_ma_bucketed us"], body, parts)

    # C5: v1 loss patterns, v1 vs final
    def wide_few_full(k):
        return k[2] in ("gate_up", "gate_up7") and k[4] in (1, 4) and k[6] == "all_max"

    def dec18(k):
        return k[3] in ("decode-1", "decode-8")

    body = []
    for R in RMAX:
        for pat, base, where in (("wide gate_up, 1-4 adapters, all_max", "b3_multi", wide_few_full),
                                 ("any shape, all >5%-slower batches", "b3_multi", lambda k: True),
                                 ("decode-1/8, all mixes", "b4_multi_copies", dec18),
                                 ("decode-1/8, all mixes", "b4_multi_shared", dec18),
                                 ("decode-1/8, all_max", "b4_multi_copies", lambda k: dec18(k) and k[6] == "all_max"),
                                 ("decode-1/8, all_max", "b4_multi_shared", lambda k: dec18(k) and k[6] == "all_max"),
                                 ("any shape, all >5%-slower batches", "b1_multi", lambda k: True)):
            row = [R, pat, base]
            for src, impl in ((v1, "rf1_ma"), (fin, "rf1_ma"), (fin, "rf2_ma_splitk")):
                xs = [x for k, x in pairs(src, base, impl, lambda k: k[0] == R and where(k))]
                if not xs:
                    row += ["-", "-"]
                    continue
                row += [f"{sum(x < SLOW for x in xs)}/{len(xs)}", f"{gm(xs):.2f}x (min {min(xs):.2f})"]
            body.append(row)
    write("C5_loss_patterns", "C5. v1 loss patterns: batches > 5% slower than the baseline, v1 rf1_ma vs final",
          "slower count / batches in the pattern, and the gmean (min) speedup.",
          ["r_max", "pattern", "baseline", "v1 rf1_ma slower", "v1 gmean", "final rf1_ma slower", "final gmean",
           "final splitk slower", "splitk gmean"], body, parts)

    # C6: worst final losses vs B3 / B4 (rf1_ma and splitk)
    body = []
    for impl in OURS:
        for base in ("b3_multi", "b4_multi_shared", "b1_multi"):
            ws = sorted((x, k) for k, x in pairs(fin, base, impl))[:5]
            for x, k in ws:
                body.append([impl, base, f"{x:.2f}x", kstr(k), f"{fin[(impl, *k)][0]:.1f}", f"{fin[(base, *k)][0]:.1f}"])
    write("C6_worst_losses", "C6. Worst 5 batches per (impl, baseline), final kernels",
          "speedup < 1 = impl slower.", ["impl", "baseline", "speedup", "batch", "impl us", "baseline us"], body, parts)

    # C7: final vs v1 kernel time, per batch, and legacy drift check
    body = []
    for R in RMAX:
        for ph in ("decode", "prefill"):
            row = [R, ph]
            for a_src, a, b_src, b in ((v1, "rf1_ma", fin, "rf1_ma"), (v1, "rf1_ma", fin, "rf2_ma_splitk"),
                                       (v1, "rf1_ma", fin, "rf1_ma_legacy"), (v1, "b3_multi", fin, "b3_multi"),
                                       (v1, "b4_multi_shared", fin, "b4_multi_shared")):
                rs = [b_src[(b, *k)][0] / t for (name, *k), (t, _) in a_src.items()
                      if name == a and k[0] == R and phase(k) == ph and (b, *k) in b_src]
                row.append(f"{gm(rs):.3f} (p5 {q(rs, .05):.2f}, p95 {q(rs, .95):.2f})" if rs else "-")
            body.append(row)
    write("C7_final_vs_v1_time", "C7. Kernel time, final run / v1 run, same batch",
          "time(final impl) / time(v1 impl); < 1 = faster now. rf1_ma_legacy and baselines are the drift checks "
          "(same code in both runs, so they should be ~1.00).",
          ["r_max", "phase", "final rf1_ma / v1 rf1_ma", "final splitk / v1 rf1_ma", "final legacy / v1 rf1_ma",
           "B3 final / v1", "B4 shared final / v1"], body, parts)

    # C8: fraction of 1.935 TB/s, 4096^2, 16 adapters, uniform/uniform (all seeds, gmean)
    BW = 1.935e12
    body = []
    for R in RMAX:
        for label in ("decode-32", "decode-128", "decode-256", "prefill-2048", "prefill-8192"):
            row = [R, label]
            for impl in ["rf1_ma", "rf2_ma_splitk", "rf2_ma_widths", "rf2_ma_bucketed", "rf1_ma_legacy", "b3_multi",
                         "b4_multi_shared"]:
                fr = [ib / BW / (t * 1e-6) for (name, r, s, sh, lb, n, pop, d), (t, ib) in fin.items()
                      if name == impl and r == R and sh == "4096x4096" and lb == label and n == 16 and pop == "uniform"
                      and d == "uniform"]
                row.append(f"{100 * gm(fr):.0f}%" if fr else "-")
            body.append(row)
    write("C8_bandwidth_4096_16", "C8. Fraction of 1.935 TB/s (ideal bytes / time), 4096x4096, 16 adapters, uniform",
          "gmean over 3 seeds.", ["r_max", "tokens", "rf1_ma", "rf2_ma_splitk", "rf2_ma_widths", "rf2_ma_bucketed",
                                   "rf1_ma_legacy", "b3_multi", "b4_multi_shared"], body, parts)

    (HERE / "COMPARE.md").write_text("# Final-kernel comparison tables (built by compare.py)\n\n"
                                     f"v1 raw: `{V1}` ({'found' if v1 else 'NOT FOUND'})\n\n" + "\n".join(parts))
    print("wrote", HERE / "COMPARE.md")


if __name__ == "__main__":
    main()
