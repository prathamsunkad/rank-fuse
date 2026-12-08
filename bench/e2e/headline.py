"""Headline table for an ICML e2e results folder: 3-seed mean +- std of max throughput,
max goodput and SLO capacity (highest offered rate with >= 90% attainment), and latency at a light load.

    python bench/e2e/headline.py results/e2e_2026-11-29_icml
"""
import json, sys, math, statistics as st, collections
D = sys.argv[1]
SLOS = ["ttft0.5_tpot0.025", "ttft0.5_tpot0.05", "ttft1_tpot0.1"]
def load(part):
    rs = [json.loads(l) for l in open(f"{D}/{part}/summary.jsonl")]
    g = collections.defaultdict(dict)
    for r in rs:
        sysname, tr = r["tag"].split("__")
        g[(sysname, tr)][r["rate"]] = r
    return g
def cap(pts, slo, thr=0.9):
    ok = [rt for rt, r in pts.items() if not math.isinf(rt) and r["slo"][slo]["attain"] >= thr]
    return max(ok) if ok else 0
def gp(pts, slo):
    return max(r["slo"][slo]["goodput"] for rt, r in pts.items() if not math.isinf(rt))
def ms(v):
    if not v:
        return "n/a"  # no run at this light-load rate (reproduce/ quick mode uses a short rate grid)
    return f"{st.mean(v):.1f} Â± {st.stdev(v):.1f}" if len(v) > 1 else f"{v[0]:.1f}"
def table(g, traces, light):
    systems = sorted({s for s, _ in g}, key=lambda s: ["base","rankfuse-skip","rankfuse","stock-full","stock-pad","stock-r8","stock-r64"].index(s))
    print(f"| system | max req/s (rate inf) | " + " | ".join(f"max goodput {s} | cap@90% {s}" for s in SLOS) + f" | TPOT p50 ms @ {light} | TTFT p50 ms @ {light} |")
    print("|---" * (3 + 2 * len(SLOS) + 1) + "|")
    out = {}
    for s in systems:
        ks = [(s, t) for t in traces if (s, t) in g]
        if not ks: continue
        row = [ms([g[k][math.inf]["req_per_s"] for k in ks])]
        for slo in SLOS:
            row += [ms([gp(g[k], slo) for k in ks]), ms([cap(g[k], slo) for k in ks])]
        row += [ms([g[k][light]["tpot"]["p50"] * 1e3 for k in ks if light in g[k]]),
                ms([g[k][light]["ttft"]["p50"] * 1e3 for k in ks if light in g[k]])]
        out[s] = ks
        print(f"| {s} | " + " | ".join(row) + " |")
for model, light in (("q05", 60), ("q7", 20)):
    for part, groups in (("B", [["uniform_s0", "uniform_s1", "uniform_s2"]]), ("A", [["skewed"], ["fixed8"], ["fixed64"], ["uniform_s0"]])):
        try: g = load(f"{model}_{part}")
        except FileNotFoundError: continue
        for trs in groups:
            print(f"\n### {model} part {part}: {', '.join(trs)}\n"); table(g, trs, light)
