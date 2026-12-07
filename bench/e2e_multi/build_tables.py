"""Headline tables (TABLES.md) and figures for the multi-adapter end-to-end serving results.

    python bench/e2e_multi/build_tables.py results/vllm_multi_e2e_2026-11-29     # Matryoshka (run_multi.py)
    python bench/e2e_multi/build_tables.py results/e2e_multi_standard_2026-11-30  # fixed rank (run_standard.py)

Reads every <folder>/<config>/{summary,stats,memory}.jsonl (smoke/ is skipped). A "setup" is
(model, r_max or rank set, N, trace or alpha); a "seed" is run_multi's --run / run_standard's
--seed. Per setup and system, over the rate sweep of each seed:

    max req/s, max out tok/s   the highest achieved over the sweep
    goodput@25 / goodput@50    the highest goodput (requests / s meeting TTFT <= 0.5 s AND TPOT <=
                               25 / 50 ms; failed requests count as misses) over the sweep
    SLO cap@50                 the highest offered rate whose attainment of that SLO is >= 90%
Three seeds -> mean +- std (std over seeds, n-1). Latency (TTFT / TPOT p50 / p99, mean over seeds)
is reported at up to three offered rates below the stock baseline's saturation (the lowest, middle
and highest rate the stock system kept up: completed >= 99% and >= 90% within
TTFT <= 2 s and TPOT <= 100 ms).

Adapter traffic is summed over the whole sweep of seed 0 and normalised per 1000 requests:
page loads, evictions, GB copied, step hit rate = 1 - (ensure calls that issued a copy, i.e.
page-table copies) / ensure calls, cold deferrals, and the host-side load time (disk loads into
the CPU cache + vLLM slot activations; page copies are asynchronous and not timed).
Adapter memory: stock = max_loras x one slot at r_max; RankFuse dense = twice that (vLLM's slots
plus the rank-major copy); paged = the page pool. KV GiB is vLLM's own number from the log.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

SLO25, SLO50 = "ttft0.5_tpot0.025", "ttft0.5_tpot0.05"
ORDER = ["base", "stock-tier", "stock-full", "stock", "rf1", "rf2", "paged-rf1", "paged-rf2",
         "paged-fit", "paged-eq", "paged-small", "fit-rf1", "fit-rf2"]
LABEL = {"stock-tier": "stock vLLM (tier copies)", "stock-full": "stock vLLM (all at r_max)", "stock": "stock vLLM",
         "rf1": "RankFuse dense rf1_ma", "rf2": "RankFuse dense rf2_ma_splitk",
         "paged-fit": "RankFuse paged rf1, pool fits all", "paged-eq": "RankFuse paged rf1, pool = stock slots",
         "paged-small": "RankFuse paged rf1, pool = 1/4 (evicts)", "paged-rf1": "RankFuse paged rf1_ma",
         "paged-rf2": "RankFuse paged rf2_ma_splitk", "fit-rf1": "RankFuse paged rf1, pool fits all (control)",
         "fit-rf2": "RankFuse paged rf2, pool fits all (control)", "base": "base model (no LoRA)"}


def load(root: Path):
    rows, stats, mem = [], {}, []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in ("smoke", "logs", "plans", "gate")):
        for name, sink in (("summary.jsonl", rows), ("memory.jsonl", mem)):
            f = d / name
            if f.exists():
                sink.extend(json.loads(x) for x in f.read_text().splitlines() if x.strip())
        f = d / "stats.jsonl"
        if f.exists():
            for x in f.read_text().splitlines():
                if x.strip():
                    s = json.loads(x)
                    stats[(s["tag"], s["rate"])] = s
    std = bool(rows) and "alpha" in rows[0]
    for s in rows:
        s["_seed"] = s.get("seed", 0) if std else s.get("run", 0)
        s["_setup"] = ((s["model"], "-".join(map(str, s["ranks"])), s["n_adapters"], f"a{s['alpha']:g}") if std else
                       (s["model"], f"R{s['r_max']}", s["n_adapters"], s["trace_name"]))
    last = {}
    for s in rows:   # the last line of a (setup, system, seed, rate) wins
        last[(s["_setup"], s["system"], s["_seed"], s["rate"])] = s
    return list(last.values()), stats, mem, std


def ms(x):
    return "-" if x is None else f"{x * 1e3:.0f}" if x >= 0.1 else f"{x * 1e3:.1f}"


def pm(v, nd=1):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{st.mean(v):.{nd}f} ± {st.stdev(v):.{nd}f}"


def sys_key(x):
    return (ORDER.index(x) if x in ORDER else 99, x)


def sustained(s):
    """Kept up: >= 99% completed and >= 90% of requests within the loosest SLO (TTFT <= 2 s, TPOT <= 100 ms)."""
    return not math.isinf(s["rate"]) and s["completed"] >= 0.99 * s["n"] and s["slo"]["ttft2_tpot0.1"]["attain"] >= 0.9


def per_seed(points):
    """setup x system -> seed -> rate -> row"""
    out = defaultdict(lambda: defaultdict(dict))
    for s in points:
        out[(s["_setup"], s["system"])][s["_seed"]][s["rate"]] = s
    return out


def seed_metrics(runs):
    m = defaultdict(list)
    for seed, by_rate in sorted(runs.items()):
        r = list(by_rate.values())
        m["thr"].append(max(x["req_per_s"] for x in r))
        top = max(x["rate"] for x in r)
        m["unsat"].append(sustained(by_rate[top]) and not math.isinf(top))
        m["tok"].append(max(x["out_tok_per_s"] for x in r))
        m["g25"].append(max(x["slo"][SLO25]["goodput"] for x in r))
        m["g50"].append(max(x["slo"][SLO50]["goodput"] for x in r))
        ok = [x["rate"] for x in r if not math.isinf(x["rate"]) and x["slo"][SLO50]["attain"] >= 0.9]
        m["cap"].append(max(ok) if ok else 0.0)
    m["n_seeds"] = len(runs)
    return m


def stock_name(systems):
    for x in ("stock", "stock-full", "stock-tier"):
        if x in systems:
            return x
    return None


def levels(table, setup, systems):
    """Up to three offered rates below the stock baseline's saturation (seed 0)."""
    sn = stock_name(systems)
    rates = sorted({x["rate"] for x in table[(setup, sn)][0].values() if sustained(x)}) if sn else []
    if not rates:
        return []
    return sorted({rates[0], rates[len(rates) // 2], rates[-1]})


def traffic(table, stats, setup, system):
    runs = table[(setup, system)]
    if 0 not in runs:
        return None
    tot, nreq = defaultdict(float), 0
    for rate, s in runs[0].items():
        nreq += s["n"]
        d = (stats.get((s["tag"], rate)) or {}).get("delta") or {}
        for k in ("disk_loads", "disk_load_s", "slot_loads", "slot_load_s"):
            tot[k] += d.get(k) or 0
        for k, v in (d.get("paging") or {}).items():
            if isinstance(v, (int, float)) and k not in ("frames", "free_frames"):
                tot["pg_" + k] += v
        for k, v in (d.get("sched") or {}).items():
            tot["sc_" + k] += v
    tot["n"] = nreq
    return tot


def adapter_gb(m):
    sz, sysn = m.get("sizes") or {}, m["system"]
    if m.get("pool_gb"):
        return m["pool_gb"], "page pool"
    if sysn == "base":
        return 0.0, "-"
    args = m.get("server_args") or []
    ml = int(args[args.index("--max-loras") + 1]) if "--max-loras" in args else 0
    gb = ml * sz.get("full_bytes", 0) / 1e9
    if sysn in ("rf1", "rf2"):
        return 2 * gb, f"{ml} slots + rank-major copy"
    return gb, f"{ml} slots x r_max"


def build(root: Path, figs: bool = True) -> str:
    rows, stats, mem, std = load(root)
    table = per_seed(rows)
    setups = sorted({s["_setup"] for s in rows}, key=lambda k: (k[0] != "q7", k[1], k[2], k[3]))
    out = [f"# {'Standard multi-LoRA (fixed rank per adapter)' if std else 'Matryoshka multi-adapter + prefix paging'}: tables",
           "", f"Generated by `bench/e2e_multi/build_tables.py {root.name}` (definitions in its docstring). "
           "Goodput@25 / @50: requests per second meeting TTFT <= 0.5 s and TPOT <= 25 / 50 ms (max over the "
           "rate sweep); SLO cap@50: highest offered rate with >= 90% attainment of the 50 ms SLO. "
           "Three seeds: mean ± std. `+` after max req/s: the system still kept up at the highest offered rate, "
           "so its maximum is a lower bound (the rate ladder stopped first).", ""]
    gpu = {}
    for f in sorted((root / "logs").glob("provenance_*.txt")):
        t = f.read_text().splitlines()
        gpu[f.stem.split("_")[1]] = next((x.split(",")[0] for x in t if x.startswith("NVIDIA")), "?")
    out += ["GPU per job: " + ", ".join(f"{j} {g.replace('NVIDIA ', '')}" for j, g in sorted(gpu.items())), ""]

    out.append("## Throughput and goodput\n")
    for setup in setups:
        systems = sorted({k[1] for k in table if k[0] == setup}, key=sys_key)
        nseed = max(len(table[(setup, x)]) for x in systems)
        out.append(f"### {setup[0]} {'ranks ' if std else 'r_max '}{setup[1].lstrip('R')}, N = {setup[2]}, "
                   f"{'Zipf alpha ' + setup[3][1:] if std else 'trace ' + setup[3]} ({nseed} seed{'s' if nseed > 1 else ''})\n")
        out.append("| system | max req/s | max out tok/s | goodput@25 | goodput@50 | SLO cap@50 (req/s) |")
        out.append("|---|---|---|---|---|---|")
        for x in systems:
            m = seed_metrics(table[(setup, x)])
            plus = "+" if m["unsat"] and all(m["unsat"]) else ""
            out.append(f"| {LABEL.get(x, x)} | {pm(m['thr'])}{plus} | {pm(m['tok'], 0)} | {pm(m['g25'])} | {pm(m['g50'])} | {pm(m['cap'])} |")
        lv = levels(table, setup, systems)
        if lv:
            out.append(f"\nLatency at offered {', '.join(f'{r:g}' for r in lv)} req/s (below the stock baseline's "
                       "saturation), mean over seeds, ms: TTFT p50 / p99 ; TPOT p50 / p99\n")
            out.append("| system | " + " | ".join(f"{r:g} req/s" for r in lv) + " |")
            out.append("|---|" + "---|" * len(lv))
            for x in systems:
                cells = []
                for r in lv:
                    pts = [by[r] for by in table[(setup, x)].values() if r in by]
                    if not pts:
                        cells.append("-")
                        continue
                    f = lambda k, p: st.mean([q[k][p] for q in pts if q[k][p] is not None]) if any(q[k][p] is not None for q in pts) else None  # noqa: E731
                    cells.append(f"{ms(f('ttft', 'p50'))} / {ms(f('ttft', 'p99'))} ; {ms(f('tpot', 'p50'))} / {ms(f('tpot', 'p99'))}"
                                 + ("" if all(sustained(q) for q in pts) else " (sat.)"))
                out.append(f"| {LABEL.get(x, x)} | " + " | ".join(cells) + " |")
        out.append("")

    out.append("## Adapter traffic (seed 0, whole rate sweep, per 1000 requests)\n")
    out.append("| setup | system | requests | page loads | evictions | GB copied | step hit rate | cold deferrals | "
               "slot loads | host load time s |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for setup in setups:
        for x in sorted({k[1] for k in table if k[0] == setup}, key=sys_key):
            if x == "base":
                continue
            t = traffic(table, stats, setup, x)
            if not t or not t["n"]:
                continue
            k = 1000 / t["n"]
            paged = t.get("pg_ensure_calls", 0) > 0
            hit = 1 - t.get("pg_table_copies", 0) / t["pg_ensure_calls"] if paged else None
            out.append(f"| {' '.join(map(str, setup))} | {x} | {int(t['n'])} | "
                       + (f"{t['pg_page_loads'] * k:.0f} | {t['pg_evictions'] * k:.0f} | {t['pg_bytes_copied'] * k / 1e9:.1f} | "
                          f"{hit:.3f} | {t.get('sc_deferred', 0) * k:.0f} | " if paged else "- | - | - | - | - | ")
                       + f"{t['slot_loads'] * k:.0f} | {(t['disk_load_s'] + t['slot_load_s']) * k:.2f} |")
    out.append("")

    out.append("## Memory\n")
    out.append("| model | config | N | system | adapter GPU memory GB | what | KV GiB | KV tokens |")
    out.append("|---|---|---|---|---|---|---|---|")
    seen = {}
    for m in mem:
        cfg = "-".join(map(str, m["ranks"])) if std else f"R{m['r_max']}"
        seen[(m["model"], cfg, m["n_adapters"], m["system"])] = m
    for key, m in sorted(seen.items(), key=lambda kv: (kv[0][0] != "q7", kv[0][1], kv[0][2], sys_key(kv[0][3]))):
        gb, what = adapter_gb(m)
        out.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {gb:.2f} | {what} | {m.get('kv_avail_gib', '-')} | "
                   f"{m.get('kv_tokens', '-')} |")
    out.append("")
    if figs:
        out += figures(root, table, setups, std)
    return "\n".join(out)


def figures(root, table, setups, std):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    color = {"stock-tier": "#999999", "stock-full": "#555555", "stock": "#555555", "rf1": "#1f77b4", "rf2": "#17becf",
             "paged-rf1": "#d62728", "paged-rf2": "#ff7f0e", "paged-fit": "#2ca02c", "paged-eq": "#d62728",
             "paged-small": "#ff7f0e", "fit-rf1": "#2ca02c", "fit-rf2": "#98df8a", "base": "#000000"}

    def curve(ax, setup, key, slo=None):
        for x in sorted({k[1] for k in table if k[0] == setup}, key=sys_key):
            if x == "base":
                continue
            runs = table[(setup, x)]
            rates = sorted({r for by in runs.values() for r in by if not math.isinf(r)})
            ys, es = [], []
            for r in rates:
                v = [(by[r]["slo"][slo]["goodput"] if slo else by[r][key]) for by in runs.values() if r in by]
                ys.append(st.mean(v))
                es.append(st.stdev(v) if len(v) > 1 else 0)
            ax.errorbar(rates, ys, yerr=es, marker="o", ms=3, capsize=2, label=LABEL.get(x, x), color=color.get(x))
        ax.grid(alpha=.3)

    # 1. goodput vs offered rate at the headline setup(s)
    if std:
        heads = [s for s in setups if s[0] == "q7" and s[1] == "8-16-32-64" and s[2] == 500 and s[3] == "a1"]
    else:
        heads = [s for s in setups if s[0] == "q7" and s[1] == "R128" and s[2] == 64 and s[3] in ("zipf1_skewlow", "zipf1_uniform")]
    if heads:
        fig, axs = plt.subplots(1, 2 * len(heads), figsize=(5.2 * 2 * len(heads), 3.8), squeeze=False)
        for i, h in enumerate(heads):
            for j, slo in enumerate((SLO25, SLO50)):
                ax = axs[0][2 * i + j]
                curve(ax, h, None, slo)
                ax.set_title(f"{h[0]} {h[1]} N={h[2]} {h[3]}\ngoodput, TTFT<=0.5s & TPOT<={25 if slo == SLO25 else 50}ms",
                             fontsize=9)
                ax.set_xlabel("offered req/s")
                ax.set_ylabel("goodput req/s")
        axs[0][0].legend(fontsize=7)
        fig.tight_layout()
        p = root / "fig_goodput_headline.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p.name)
        # 2. TPOT p50 and TTFT p99 vs offered rate at the first headline setup
        fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8))
        for ax, (k, pct, lab) in zip(axs, (("tpot", "p50", "TPOT p50 (s)"), ("ttft", "p99", "TTFT p99 (s)"))):
            for x in sorted({kk[1] for kk in table if kk[0] == heads[0]}, key=sys_key):
                runs = table[(heads[0], x)]
                rates = sorted({r for by in runs.values() for r in by if not math.isinf(r)})
                ys = [st.mean([by[r][k][pct] for by in runs.values() if r in by and by[r][k][pct] is not None] or [float("nan")])
                      for r in rates]
                ax.plot(rates, ys, marker="o", ms=3, label=LABEL.get(x, x), color=color.get(x))
            ax.set_yscale("log")
            ax.set_xlabel("offered req/s")
            ax.set_ylabel(lab)
            ax.grid(alpha=.3)
            ax.set_title(f"{heads[0][0]} {heads[0][1]} N={heads[0][2]} {heads[0][3]}", fontsize=9)
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        p = root / "fig_latency_headline.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p.name)

    # 3. max throughput (seed 0..) vs number of adapters
    groups = defaultdict(list)
    for s in setups:
        if (std and s[3] == "a1") or (not std and s[3] == "zipf1_skewlow"):
            groups[(s[0], s[1])].append(s)
    groups = {k: sorted(v, key=lambda s: s[2]) for k, v in groups.items() if len(v) > 1}
    if groups:
        fig, axs = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.8), squeeze=False)
        for ax, (g, ss) in zip(axs[0], sorted(groups.items(), key=lambda kv: kv[0][0] != "q7")):
            systems = sorted({k[1] for k in table for s in ss if k[0] == s}, key=sys_key)
            for x in systems:
                if x == "base":
                    continue
                xs, ys = [], []
                for s in ss:
                    if (s, x) in table:
                        xs.append(s[2])
                        ys.append(st.mean(seed_metrics(table[(s, x)])["g50"]))
                ax.plot(xs, ys, marker="o", label=LABEL.get(x, x), color=color.get(x))
            ax.set_xscale("log")
            ax.set_xlabel("adapters N")
            ax.set_ylabel("max goodput@50 (req/s)")
            ax.set_title(f"{g[0]} {g[1]}, {'Zipf 1' if std else 'Zipf 1, ranks skewed low'}", fontsize=9)
            ax.grid(alpha=.3)
        axs[0][0].legend(fontsize=7)
        fig.tight_layout()
        p = root / "fig_scaling_n.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p.name)
    return ["## Figures", ""] + [f"- `{m}`" for m in made] + [""]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--no-figs", action="store_true")
    a = p.parse_args(argv)
    root = Path(a.folder)
    text = build(root, figs=not a.no_figs)
    (root / "TABLES.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
