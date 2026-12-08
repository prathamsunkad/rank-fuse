"""Tables for the standard multi-LoRA benchmark (fixed rank per adapter, Punica distributions) in raw/*.jsonl.
Writes tables/S*.{md,csv} and STANDARD.md.

    python3 build_standard.py

Speedup = time(baseline) / time(impl) for the same (rank_cfg, punica_dist, shape, tokens, seed); gmean (min-max);
"slower" counts batches with speedup < 0.95x, as the final sweep's compare.py. "best baseline" = the fastest of
B1/B3/B4-copies/B4-shared that supports the batch.
"""

from __future__ import annotations

import os
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "a100_2026-11-27_multi_final"))
import compare as C  # noqa: E402  (gm, summ, write, SLOW)

OUT = Path(os.environ.get("RF_OUT", HERE))  # reproduce/ points this at a fresh run's folder
C.TABLES = OUT / "tables"
BASES = ["b1_multi", "b3_multi", "b4_multi_copies", "b4_multi_shared"]
OURS = ["rf1_ma", "rf2_ma_splitk"]
RCFG = ["fixed_8", "fixed_16", "fixed_32", "fixed_64", "fixed_128", "mixed_8_16_32_64", "mixed_8_16_32_64_128"]
DISTS = ["distinct", "uniform", "skewed", "identical"]
LABELS = ["decode-1", "decode-8", "decode-32", "decode-128", "decode-256", "prefill-2048", "prefill-8192"]
SHAPES = ["4096x4096", "q_o", "k_v", "gate_up", "down", "q7_o", "kv7", "gate_up7", "down7"]


def load():
    idx, unsup = {}, Counter()
    for f in sorted((OUT / "raw").glob("standard-*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r.get("unsupported"):
                unsup[(r["impl"], r["rank_cfg"], r["shape"])] += 1
                continue
            # RF_ANY_GPU=1 (set by reproduce/ on other GPUs) accepts rows from any GPU
            assert not r["error"] and (r["gpu"] == "NVIDIA A100 80GB PCIe" or os.environ.get("RF_ANY_GPU") == "1"), r
            idx[(r["impl"], r["rank_cfg"], r["punica_dist"], r["shape"], r["label"], r["seed"])] = r["median_us"]
    return idx, unsup


def sp(idx, base, impl, where):
    """speedups time(base)/time(impl); base may be 'best' (fastest supported baseline)."""
    out = []
    for (name, *k), t in idx.items():
        if name != impl or not where(k):
            continue
        if base == "best":
            bt = [idx[(b, *k)] for b in BASES if (b, *k) in idx]
            if bt:
                out.append(min(bt) / t)
        elif (base, *k) in idx:
            out.append(idx[(base, *k)] / t)
    return out


def cell(xs):
    return f"{C.gm(xs):.2f} [{sum(x < C.SLOW for x in xs)}/{len(xs)}]" if xs else "-"


def main() -> None:
    idx, unsup = load()
    ph = lambda k: "decode" if k[3].startswith("decode") else "prefill"  # noqa: E731
    parts = []

    body = []
    for rc in RCFG:
        for p in ("decode", "prefill"):
            for base in BASES + ["best"]:
                row = [rc, p, base]
                for impl in OURS:
                    s = C.summ(sp(idx, base, impl, lambda k: k[0] == rc and ph(k) == p))
                    row += [s[0], s[1]]
                body.append(row)
    C.write("S1_headline", "S1. Standard multi-LoRA: speedup vs baselines by rank configuration",
            "time(baseline)/time(impl), gmean (min-max) over 9 shapes x 4 Punica distributions x token counts "
            "(decode 5, prefill 2) x 3 seeds; slower = batches < 0.95x. best = fastest supported baseline per batch.",
            ["rank_cfg", "phase", "baseline", "rf1_ma", "slower", "rf2_ma_splitk", "slower"], body, parts)

    body = []
    for rc in RCFG:
        for d in DISTS:
            for p in ("decode", "prefill"):
                row = [rc, d, p] + [cell(sp(idx, b, "rf2_ma_splitk", lambda k: k[0] == rc and k[1] == d and ph(k) == p))
                                    for b in BASES + ["best"]]
                body.append(row)
    C.write("S2_by_distribution", "S2. rf2_ma_splitk speedup by Punica distribution",
            "gmean speedup [batches < 0.95x / batches], all 9 shapes and 3 seeds.",
            ["rank_cfg", "dist", "phase"] + [f"vs {b}" for b in BASES + ["best"]], body, parts)

    body = []
    for rc in RCFG:
        for lab in LABELS:
            row = [rc, lab] + [cell(sp(idx, b, "rf2_ma_splitk", lambda k: k[0] == rc and k[3] == lab))
                               for b in BASES + ["best"]]
            body.append(row)
    C.write("S3_by_tokens", "S3. rf2_ma_splitk speedup by token count",
            "gmean speedup [batches < 0.95x / batches], all shapes, distributions and seeds.",
            ["rank_cfg", "tokens"] + [f"vs {b}" for b in BASES + ["best"]], body, parts)

    body = []
    for sh in SHAPES:
        for p in ("decode", "prefill"):
            row = [sh, p] + [cell(sp(idx, "best", "rf2_ma_splitk", lambda k: k[2] == sh and k[0] == rc and ph(k) == p))
                             for rc in RCFG]
            body.append(row)
    C.write("S4_by_shape", "S4. rf2_ma_splitk speedup vs the best baseline, by shape and rank configuration",
            "gmean speedup [batches < 0.95x / batches] over 4 distributions, token counts and 3 seeds.",
            ["shape", "phase"] + RCFG, body, parts)

    # who wins each batch (fastest of all 6 impls), and which baseline is the best one
    body = []
    for rc in RCFG:
        for lab in LABELS:
            win, bestb = Counter(), Counter()
            for (name, *k), t in idx.items():
                if name != "rf2_ma_splitk" or k[0] != rc or k[3] != lab:
                    continue
                ts = {i: idx[(i, *k)] for i in OURS + BASES if (i, *k) in idx}
                win[min(ts, key=ts.get)] += 1
                bestb[min((b for b in BASES if b in ts), key=ts.get)] += 1
            n = sum(win.values())
            body.append([rc, lab, n] + [f"{win[i]}" for i in OURS + BASES] + [", ".join(f"{b}:{c}" for b, c in bestb.most_common())])
    C.write("S5_winners", "S5. Fastest implementation per batch",
            "Number of batches (9 shapes x 4 distributions x 3 seeds) each implementation is fastest on; last column: "
            "which baseline is the best baseline and how often.",
            ["rank_cfg", "tokens", "batches"] + OURS + BASES + ["best baseline"], body, parts)

    # worst losses of splitk vs best baseline, aggregated over seeds
    agg = defaultdict(list)
    for (name, *k), t in idx.items():
        if name == "rf2_ma_splitk":
            bt = {b: idx[(b, *k)] for b in BASES if (b, *k) in idx}
            b = min(bt, key=bt.get)
            agg[(k[0], k[1], k[2], k[3])].append((bt[b] / t, b, t, bt[b]))
    rows = []
    for key, v in agg.items():
        g = C.gm([x[0] for x in v])
        if g < C.SLOW:
            rows.append(list(key) + [f"{g:.2f}", Counter(x[1] for x in v).most_common(1)[0][0],
                                     f"{C.gm([x[2] for x in v]):.1f}", f"{C.gm([x[3] for x in v]):.1f}"])
    rows.sort(key=lambda r: float(r[4]))
    C.write("S6_losses", "S6. Configurations where rf2_ma_splitk is slower than the best baseline",
            f"(rank_cfg, dist, shape, tokens) with gmean-over-seeds speedup < 0.95x vs the best baseline: {len(rows)} "
            f"of {len(agg)}. Times are gmean microseconds.",
            ["rank_cfg", "dist", "shape", "tokens", "speedup", "best baseline", "splitk us", "baseline us"], rows, parts)

    body = [[i, rc, sh, n] for (i, rc, sh), n in sorted(unsup.items())]
    C.write("S7_unsupported", "S7. Unsupported (implementation, rank config, shape)",
            "Rows the baseline cannot run (counted over distributions x token counts x seeds).",
            ["impl", "rank_cfg", "shape", "rows"], body, parts)

    (OUT / "STANDARD.md").write_text("# Standard multi-LoRA benchmark tables (built by build_standard.py)\n\n" + "\n".join(parts))
    print("wrote", OUT / "STANDARD.md", len(idx), "timed rows")


if __name__ == "__main__":
    main()
