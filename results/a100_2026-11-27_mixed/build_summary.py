"""Tables for the rf2_mixed sweep (chunked-prefill steps), 27 Nov 2026.

    python results/a100_2026-11-27_mixed/build_summary.py results/raw/rf2_mixed-<gpu>-<stamp>.csv \
        [--ice ICE_CSV ...] [--medians OUT.csv]

Prints the tables used in SUMMARY.md. --ice compares against Pratham's ICE run of the same grid
(results/a100_2026-11-23_mixed/raw/single-mixed-r{128,256}.csv on pratham/newmultiadapter).
--medians writes one row per workload and kernel: median over seeds of each seed's median_us.
Plain Python (the rankfuse env has no pandas).
"""
import argparse, csv, math, re, statistics
from collections import defaultdict

KEY = ["r_max", "lengths", "num_requests", "dist", "prefill_dist", "request_order"]
STEP_ORDER = {"decode_only": 0, "one_prompt_fills": 1, "short_prompts": 2, "partial_prefills": 3}


def step(lengths):
    if not lengths:
        return "decode_only", "-"
    m = re.match(r"chunked_(\d+)_(\d+)", lengths)
    if m:
        b, c = m.groups()
        return ("one_prompt_fills" if b == c else "partial_prefills"), b
    return "short_prompts", re.match(r"serving_\d+_(\d+)", lengths).group(1)


def load(paths):
    """workload -> impl -> (median_us over seeds, median prepare_us over seeds)."""
    t, p = defaultdict(list), defaultdict(list)
    for path in paths:
        for r in csv.DictReader(open(path)):
            if r["impl"] == "rf1_fused" and r["impl_pass"] == "1":
                continue  # second rf1 pass is the noise check
            k = tuple(r[c] for c in KEY) + (r["impl"],)
            t[k].append(float(r["median_us"]))
            if r["prepare_us"]:
                p[k].append(float(r["prepare_us"]))
    w = defaultdict(dict)
    for k, v in t.items():
        w[k[:-1]][k[-1]] = (statistics.median(v), statistics.median(p[k]) if p[k] else float("nan"))
    return w


def noise(paths):
    """rf1_fused pass 1 / pass 0 per row."""
    a = {}
    out = []
    for path in paths:
        for r in csv.DictReader(open(path)):
            if r["impl"] != "rf1_fused":
                continue
            k = tuple(r[c] for c in KEY) + (r["seed"],)
            a.setdefault(k, {})[r["impl_pass"]] = float(r["median_us"])
    for v in a.values():
        if "0" in v and "1" in v:
            out.append(v["1"] / v["0"])
    return out


def attrs(wk):
    a = dict(zip(KEY, wk))
    a["step"], a["budget"] = step(a["lengths"])
    a["prefill_dist"] = a["prefill_dist"] or "same"
    return a


def geo(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def sort_key(g):
    return tuple(int(x) if str(x).isdigit() else STEP_ORDER.get(x, 9) if x in STEP_ORDER else str(x) for x in g)


def comp(w, num, den, order, label, by=("r_max", "step", "budget")):
    groups, allx = defaultdict(list), []
    for wk, m in w.items():
        a = attrs(wk)
        if a["request_order"] != order or num not in m or den not in m:
            continue
        x = m[den][0] / m[num][0]
        groups[tuple(a[b] for b in by)].append(x)
        allx.append(x)
    print(f"\n## {label}: geomean {geo(allx):.2f}x, wins {sum(x > 1.02 for x in allx)}/{len(allx)}, "
          f"losses {sum(x < 0.98 for x in allx)}, min {min(allx):.2f}")
    print(" | ".join(by) + " | geomean | wins/n | losses | min")
    for g in sorted(groups, key=sort_key):
        v = groups[g]
        print(" | ".join(map(str, g)) + f" | {geo(v):.2f}x | {sum(x > 1.02 for x in v)}/{len(v)} | "
              f"{sum(x < 0.98 for x in v)} | {min(v):.2f}")


def prepare(w):
    print("\n## prepare_us (host plan build, not in the timed graph): median by kernel and r_max")
    g = defaultdict(list)
    for wk, m in w.items():
        a = attrs(wk)
        for impl, (_, pr) in m.items():
            if not math.isnan(pr):
                g[(impl, a["r_max"], a["request_order"])].append(pr)
    for k in sorted(g):
        v = g[k]
        print(f"{k[0]} | r_max {k[1]} | {k[2]} | median {statistics.median(v):.0f} us | max {max(v):.0f} us")


def cross(w, ice):
    print("\n## Phoenix vs ICE on the same workloads")
    print("kernel | n | ICE/Phoenix time, geomean | p10-p90")
    impls = sorted({i for m in w.values() for i in m})
    for impl in impls:
        v = sorted(ice[k][impl][0] / w[k][impl][0] for k in w if k in ice and impl in ice[k] and impl in w[k])
        if v:
            print(f"{impl} | {len(v)} | {geo(v):.3f} | {v[len(v) // 10]:.3f}-{v[9 * len(v) // 10]:.3f}")
    for num, den, order in [("rf2_ranges", "b1_padded", "sorted"), ("rf2_index", "b1_padded", "random"),
                            ("rf1_fused", "b1_padded", "random")]:
        ph, ic = [], []
        for k in w:
            if k in ice and attrs(k)["request_order"] == order and all(i in w[k] and i in ice[k] for i in (num, den)):
                ph.append(w[k][den][0] / w[k][num][0])
                ic.append(ice[k][den][0] / ice[k][num][0])
        agree = sum((a > 1.02) == (b > 1.02) and (a < 0.98) == (b < 0.98) for a, b in zip(ph, ic))
        print(f"{num} vs {den} ({order}): Phoenix {geo(ph):.2f}x, ICE {geo(ic):.2f}x over {len(ph)} workloads; "
              f"same win/tie/loss call in {agree}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--ice", nargs="*", default=[])
    ap.add_argument("--medians")
    ap.add_argument("--prepare", action="store_true", help="also print prepare_us (cold, one call)")
    a = ap.parse_args()
    w = load(a.csv)
    n = noise(a.csv)
    impls = sorted({i for m in w.values() for i in m})
    print(f"workloads {len(w)}, kernels {impls}")
    n.sort()
    print(f"rf1_fused pass 1 / pass 0: median {statistics.median(n):.3f}, p10-p90 "
          f"{n[len(n) // 10]:.3f}-{n[9 * len(n) // 10]:.3f} ({len(n)} rows)")
    comp(w, "rf2_ranges", "b1_padded", "sorted", "rf2_ranges (sorted) vs B1")
    comp(w, "rf2_ranges", "rf1_fused", "sorted", "rf2_ranges (sorted) vs RF1 (sorted)")
    comp(w, "rf1_fused", "b1_padded", "random", "RF1 (random) vs B1")
    comp(w, "rf2_index", "b1_padded", "random", "rf2_index (random) vs B1")
    comp(w, "rf2_bucketed_tuned", "b1_padded", "random", "rf2_bucketed_tuned (random) vs B1")
    comp(w, "rf2_segment", "b1_padded", "sorted", "rf2_segment (sorted) vs B1")
    for impl, order in [("rf2_ranges", "sorted"), ("rf2_index", "random"), ("rf1_fused", "random")]:
        comp(w, impl, "b1_padded", order, f"{impl} ({order}) vs B1 by prompt rank mix", by=("r_max", "prefill_dist"))
    comp(w, "rf2_ranges", "b1_padded", "sorted", "rf2_ranges (sorted) vs B1 by decode count",
         by=("r_max", "num_requests"))
    if a.prepare:
        prepare(w)  # one cold call per workload: first-call overhead included, not a host-cost estimate
    if a.ice:
        cross(w, load(a.ice))
    if a.medians:
        with open(a.medians, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(KEY + ["step", "budget", "impl", "median_us", "prepare_us"])
            for wk in sorted(w):
                at = attrs(wk)
                for impl, (us, pr) in sorted(w[wk].items()):
                    out.writerow(list(wk) + [at["step"], at["budget"], impl, f"{us:.2f}", f"{pr:.0f}"])


if __name__ == "__main__":
    main()
