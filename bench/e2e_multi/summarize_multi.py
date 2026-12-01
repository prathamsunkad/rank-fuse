"""Markdown tables from the multi-adapter e2e results (run_multi.py output folders).

    python bench/e2e_multi/summarize_multi.py <results root> [--slo ttft1_tpot0.1] [--attain 0.9] > tables.md

Reads every <root>/**/summary.jsonl, stats.jsonl and memory.jsonl. The last line of a
(tag, rate, run) wins. Tables:
  1. headline per (model, r_max, N, trace): per system, peak throughput over the rate sweep,
     SLO capacity (the highest offered rate whose SLO attainment >= --attain; mean over runs),
     goodput there, and TTFT / TPOT p50 / p90 / p99 at the highest rate every system sustained;
  2. memory per (model, r_max, N, system): KV tokens / GiB, pool GB, GPU memory used;
  3. paging per point: page loads, evictions, GB copied, budget skips, deferrals, prefetches,
     disk loads, slot loads (stock / dense).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ORDER = ["base", "stock-tier", "stock-full", "rf1", "rf2", "paged-fit", "paged-eq", "paged-small"]


def load(root: Path):
    summ, stats, mem = {}, {}, {}
    for f in root.rglob("summary.jsonl"):
        if "/runs/" in str(f):
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                s = json.loads(line)
                if "system" not in s:
                    continue
                summ[(s["tag"], s["rate"], s.get("run", 0))] = s
    for f in root.rglob("stats.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                s = json.loads(line)
                stats[(s["tag"], s["rate"], s.get("run", 0))] = s
    for f in root.rglob("memory.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                m = json.loads(line)
                mem[m["tag"]] = m
    return list(summ.values()), stats, mem


def ms(x):
    return "-" if x is None else f"{x * 1e3:.0f}" if x >= 0.1 else f"{x * 1e3:.1f}"


def f1(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def sys_key(s):
    return (ORDER.index(s) if s in ORDER else 99, s)


def headline(rows, slo, attain):
    by = defaultdict(list)
    for s in rows:
        by[(s["model"], s["r_max"], s["n_adapters"], s["trace_name"])].append(s)
    out = []
    for (m, r, n, tr), ss in sorted(by.items()):
        systems = sorted({s["system"] for s in ss}, key=sys_key)
        # highest rate every LoRA system sustained (completed >= 99%, req/s >= 0.9 x rate)
        ok_rates = defaultdict(set)
        for s in ss:
            if not math.isinf(s["rate"]) and s["completed"] >= 0.99 * s["n"] and s["req_per_s"] >= 0.9 * s["rate"]:
                ok_rates[s["system"]].add(s["rate"])
        lora_sys = [x for x in systems if x != "base"]
        common = set.intersection(*[ok_rates[x] for x in lora_sys]) if lora_sys and all(ok_rates[x] for x in lora_sys) else set()
        ref = max(common) if common else None
        out.append(f"\n### {m} r_max {r}, N = {n}, trace {tr}\n")
        out.append(f"SLO {slo}, capacity = highest offered rate with attainment >= {attain:.0%}; latencies at the "
                   f"highest rate every system sustained: {ref if ref is not None else 'none'} req/s\n")
        out.append("| system | runs | peak req/s | peak out tok/s | SLO capacity (req/s) | goodput there | "
                   "TTFT p50/p90/p99 ms | TPOT p50/p90/p99 ms |")
        out.append("|---|---|---|---|---|---|---|---|")
        for x in systems:
            mine = [s for s in ss if s["system"] == x]
            runs = sorted({s.get("run", 0) for s in mine})
            peak = max(s["req_per_s"] for s in mine)
            peak_tok = max(s["out_tok_per_s"] for s in mine)
            caps, goods = [], []
            for rn in runs:
                good = [s for s in mine if s.get("run", 0) == rn and not math.isinf(s["rate"])
                        and s["slo"].get(slo, {}).get("attain", 0) >= attain]
                best = max(good, key=lambda s: s["rate"]) if good else None
                caps.append(best["rate"] if best else 0.0)
                goods.append(best["slo"][slo]["goodput"] if best else 0.0)
            cap = sum(caps) / len(caps)
            capstr = f1(cap) + (f" ({min(caps):g}-{max(caps):g})" if len(caps) > 1 and min(caps) != max(caps) else "")
            at = [s for s in mine if s["rate"] == ref]
            lat = "-", "-"
            if at:
                a0 = at[0]
                lat = ("/".join(ms(a0["ttft"][p]) for p in ("p50", "p90", "p99")),
                       "/".join(ms(a0["tpot"][p]) for p in ("p50", "p90", "p99")))
            out.append(f"| {x} | {len(runs)} | {f1(peak)} | {peak_tok:.0f} | {capstr} | {f1(sum(goods) / len(goods))} | "
                       f"{lat[0]} | {lat[1]} |")
    return "\n".join(out)


def memory_table(mem):
    out = ["| model | r_max | N | system | max_loras | max_cpu_loras | pool GB | KV GiB | KV tokens | GPU used MiB | startup s |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    seen = {}
    for m in mem.values():
        seen[(m["model"], m["r_max"], m["n_adapters"], m["system"])] = m
    for (mo, r, n, sy), m in sorted(seen.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], sys_key(kv[0][3]))):
        a = m.get("server_args", [])
        get = lambda flag: a[a.index(flag) + 1] if flag in a else "-"  # noqa: E731
        out.append(f"| {mo} | {r} | {n} | {sy} | {get('--max-loras')} | {get('--max-cpu-loras')} | {m.get('pool_gb', '-')} | "
                   f"{m.get('kv_avail_gib', '-')} | {m.get('kv_tokens', '-')} | {m.get('gpu_mem_used_mib', '-')} | "
                   f"{m.get('startup_s', 0):.0f} |")
    return "\n".join(out)


def paging_table(rows, stats):
    out = ["| model | r_max | N | trace | system | rate | req/s | page loads | evictions | GB copied | budget skips | "
           "deferred | prefetched | disk loads (s) | slot loads |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(rows, key=lambda s: (s["model"], s["r_max"], s["n_adapters"], s["trace_name"], sys_key(s["system"]),
                                         s.get("run", 0), s["rate"])):
        if s["system"] == "base":
            continue
        st = stats.get((s["tag"], s["rate"], s.get("run", 0)), {})
        d = st.get("delta") or {}
        pg, sc = d.get("paging") or {}, d.get("sched") or {}
        gb = pg.get("bytes_copied")
        out.append(f"| {s['model']} | {s['r_max']} | {s['n_adapters']} | {s['trace_name']} | {s['system']} | {s['rate']:g} | "
                   f"{f1(s['req_per_s'])} | {pg.get('page_loads', '-')} | {pg.get('evictions', '-')} | "
                   f"{'-' if gb is None else f'{gb / 1e9:.1f}'} | {sc.get('budget_skips', '-')} | {sc.get('deferred', '-')} | "
                   f"{sc.get('prefetched', '-')} | {d.get('disk_loads', '-')} ({f1(d.get('disk_load_s'))}) | {d.get('slot_loads', '-')} |")
    return "\n".join(out)


def all_points(rows, slo):
    out = [f"| model | r_max | N | trace | system | run | rate | done | req/s | out tok/s | TTFT p50/p90/p99 ms | "
           f"TPOT p50/p90/p99 ms | {slo} attain | goodput | KV mean | waiting max | lag |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(rows, key=lambda s: (s["model"], s["r_max"], s["n_adapters"], s["trace_name"], sys_key(s["system"]),
                                         s.get("run", 0), s["rate"])):
        sv = s.get("server") or {}
        kv = (sv.get("kv_cache_usage") or {}).get("mean")
        wt = (sv.get("waiting") or {}).get("max")
        sl = s["slo"].get(slo, {})
        out.append(f"| {s['model']} | {s['r_max']} | {s['n_adapters']} | {s['trace_name']} | {s['system']} | {s.get('run', 0)} | "
                   f"{s['rate']:g} | {s['completed']}/{s['n']} | {f1(s['req_per_s'])} | {s['out_tok_per_s']:.0f} | "
                   + "/".join(ms(s["ttft"][p]) for p in ("p50", "p90", "p99")) + " | "
                   + "/".join(ms(s["tpot"][p]) for p in ("p50", "p90", "p99")) + " | "
                   f"{f1(sl.get('attain'), 2)} | {f1(sl.get('goodput'))} | {'-' if kv is None else f'{kv * 100:.0f}%'} | "
                   f"{'-' if wt is None else f'{wt:.0f}'} | {'LAG' if s.get('client_lag_flag') else ''} |")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--slo", default="ttft1_tpot0.1")
    p.add_argument("--attain", type=float, default=0.9)
    p.add_argument("--section", choices=["all", "headline", "memory", "paging", "points"], default="all")
    a = p.parse_args(argv)
    rows, stats, mem = load(Path(a.root))
    if a.section in ("all", "headline"):
        print("## Headline\n" + headline(rows, a.slo, a.attain))
    if a.section in ("all", "memory"):
        print("\n## Memory\n\n" + memory_table(mem))
    if a.section in ("all", "paging"):
        print("\n## Adapter traffic per point\n\n" + paging_table(rows, stats))
    if a.section in ("all", "points"):
        print("\n## Every point\n\n" + all_points(rows, a.slo))


if __name__ == "__main__":
    main()
