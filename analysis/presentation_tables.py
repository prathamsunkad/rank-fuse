"""Tables for the final presentation: B1 vs B3, B1 vs RF1, RF1 vs RF2, and full appendix tables.

    python analysis/presentation_tables.py > results/PRESENTATION_TABLES.md

Sources (all A100 80GB PCIe, 4096 x 4096 fp16, add mode, CUDA-graph timing, L2 flushed):
  * results/a100_2026-11-15/raw_medians.csv: curated prefill / decode mixes (rf2_ideal, rf2_skew).
  * results/a100_2026-11-27_mixed/raw_medians.csv: mixed (chunked-prefill) steps, single adapter.
  * Pratham's ICE run of the mixed grid with B3 (vLLM kernels), read from git:
    refs/remotes/origin/pratham/newmultiadapter:results/a100_2026-11-23_mixed/raw/single-mixed-r{64,128,256}.csv

Conventions follow the two summaries: speedup = baseline time / kernel time on the same batch,
geomean over workloads, win = more than 2% faster, loss = more than 2% slower. Each kernel is read
on the order its assumption needs: sorted for rf2_ranges / rf2_segment, random for rf2_index /
rf2_bucketed_tuned. In the curated sweep, order-independent kernels (RF1, B1, bucketed) use the
median over both orders, as in the 15 Nov summary; in the mixed sweep every ratio is within one
order's row, as in build_summary.py. Plain Python (no pandas).
"""
import csv, io, math, re, statistics, subprocess, sys
from collections import defaultdict

CURATED = "results/a100_2026-11-15/raw_medians.csv"
MIXED = "results/a100_2026-11-27_mixed/raw_medians.csv"
ICE_REF = "refs/remotes/origin/pratham/newmultiadapter"
ICE_PATH = "results/a100_2026-11-23_mixed/raw/single-mixed-r{}.csv"

# Slide names: how tokens are found (Sorted / Index) and whether each bucket gets its own launch.
RF2 = [  # (slide name, code name, order it is read on)
    ("RF2 Sorted", "rf2_segment", "sorted"),
    ("RF2 Sorted + Buckets", "rf2_ranges", "sorted"),
    ("RF2 Index", "rf2_index", "random"),
    ("RF2 Index + Buckets", "rf2_bucketed_tuned", "random"),
]
MAIN = "rf2_ranges"
STEP_ORDER = {"decode_only": 0, "one_prompt_fills": 1, "short_prompts": 2, "partial_prefills": 3}
STEP_NAME = {"decode_only": "Decode only", "one_prompt_fills": "One prompt fills",
             "short_prompts": "Short prompts", "partial_prefills": "Partial prefills"}
MIX_ORDER = ["low_frac_25", "low_frac_50", "low_frac_75", "low_frac_90", "low_frac_99", "low_frac_100",
             "skew_low", "zipf_1", "zipf_2"]


def geo(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def summ(v):
    """'1.23× (w/n)' plus losses when there are any."""
    w, l = sum(x > 1.02 for x in v), sum(x < 0.98 for x in v)
    s = f"{geo(v):.2f}× ({w}/{len(v)})"
    return s + (f", {l} lost" if l else "")


def row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(head, rows):
    out = [row(head), row(["---"] * len(head))]
    out += [row(r) for r in rows]
    return "\n".join(out)


def step(lengths):
    if not lengths:
        return "decode_only", "-"
    m = re.match(r"chunked_(\d+)_(\d+)", lengths)
    if m:
        b, c = m.groups()
        return ("one_prompt_fills" if b == c else "partial_prefills"), b
    return "short_prompts", re.match(r"serving_\d+_(\d+)", lengths).group(1)


def step_key(k):
    return (STEP_ORDER[k[0]], int(k[1]) if k[1] != "-" else 0)


# ---------------------------------------------------------------- loading

def load_curated():
    """workload (r_max, sweep, dist, num_requests, tokens_per_request) -> {impl: us} on each order."""
    w = defaultdict(lambda: {"sorted": {}, "random": {}})
    for r in csv.DictReader(open(CURATED)):
        k = (int(r["r_max"]), r["sweep"], r["dist"], int(r["num_requests"]), int(r["tokens_per_request"]))
        for c, v in r.items():
            if c.endswith("_us") and v:
                w[k][r["request_order"]][c[:-3]] = float(v)
    out = {}
    for k, o in w.items():
        both = {i: statistics.median([o["sorted"][i], o["random"][i]]) for i in o["sorted"] if i in o["random"]}
        out[k] = {"sorted": o["sorted"], "random": o["random"], "both": both}
    return out


def cur_time(o, impl, order):
    """Curated: order-independent kernels use the median over both orders."""
    if impl in ("rf1_fused", "b1_padded", "rf2_bucketed", "rf2_bucketed_tuned"):
        return o["both"][impl]
    return o[order][impl]


MKEY = ["r_max", "lengths", "num_requests", "dist", "prefill_dist", "request_order"]


def load_mixed_rows(rows):
    """workload key (MKEY) -> {impl: median over seeds}. Skips rf1_fused's second (noise) pass."""
    t = defaultdict(list)
    for r in rows:
        if r.get("impl_pass") == "1" and r["impl"] == "rf1_fused":
            continue
        t[tuple(r[c] for c in MKEY) + (r["impl"],)].append(float(r["median_us"]))
    w = defaultdict(dict)
    for k, v in t.items():
        w[k[:-1]][k[-1]] = statistics.median(v)
    return w


def load_mixed():
    return load_mixed_rows(csv.DictReader(open(MIXED)))


def load_ice():
    rows = []
    for rm in (64, 128, 256):
        s = subprocess.run(["git", "show", f"{ICE_REF}:{ICE_PATH.format(rm)}"], capture_output=True, text=True,
                           check=True).stdout
        rows += list(csv.DictReader(io.StringIO(s)))
    return load_mixed_rows(rows)


def mattrs(k):
    a = dict(zip(MKEY, k))
    a["r_max"] = int(a["r_max"])
    a["step"], a["budget"] = step(a["lengths"])
    a["prefill_dist"] = a["prefill_dist"] or "same"
    return a


# ---------------------------------------------------------------- comparisons

def curated_groups(cur, num, den, num_order, den_order=None):
    """(r_max, phase) -> list of den/num speedups."""
    g = defaultdict(list)
    for k, o in cur.items():
        phase = "decode" if k[4] == 1 else "prefill"
        g[(k[0], phase)].append(cur_time(o, den, den_order or num_order) / cur_time(o, num, num_order))
    return g


def mixed_groups(w, num, den, order, by=("r_max", "step", "budget")):
    g = defaultdict(list)
    for k, m in w.items():
        a = mattrs(k)
        if a["request_order"] != order or num not in m or den not in m:
            continue
        g[tuple(a[b] for b in by)].append(m[den] / m[num])
    return g


def all_of(g):
    return [x for v in g.values() for x in v]


def phase_rows(groups_by_col):
    keys = sorted({k for g in groups_by_col for k in g}, key=lambda k: (k[0], k[1] != "prefill"))
    return [[f"{k[0]} {k[1]}"] + [summ(g[k]) for g in groups_by_col] for k in keys]


def step_rows(groups_by_col, r_maxes):
    out = []
    steps = sorted({k[1:] for g in groups_by_col for k in g}, key=step_key)
    for s in steps:
        cells = [STEP_NAME[s[0]], s[1]]
        for g in groups_by_col:
            for rm in r_maxes:
                cells.append(summ(g[(rm,) + s]) if (rm,) + s in g else "–")
        out.append(cells)
    return out


# ---------------------------------------------------------------- sections

def section_b3(ice):
    print("## 1. B1 vs B3: one shared copy vs vLLM's one adapter per rank\n")
    print("B3 is vLLM 0.32's own LoRA kernels (`_lora_shrink` / `_lora_expand`) with every rank tier "
          "registered as a separate adapter padded to r_max, which is how stock vLLM serves a Matryoshka "
          "adapter. B1 is one shared copy in plain PyTorch. Source: Pratham's ICE run of the mixed grid "
          "(A100 80GB PCIe, 23–24 Nov), sorted order, single adapter; our Phoenix run of the same grid "
          "matches it within about 1% per kernel. **Speedup = B3 time / B1 time** (above 1× means B1 is "
          "faster).\n")
    g = mixed_groups(ice, "b1_padded", "b3_vllm", "sorted")
    print(table(["Step type", "Budget", "r_max 64", "r_max 128", "r_max 256"], step_rows([g], [64, 128, 256])))
    byr = mixed_groups(ice, "b1_padded", "b3_vllm", "sorted", by=("r_max",))
    print()
    print(table(["r_max", "B1 vs B3, all step types"], [[k[0], summ(v)] for k, v in sorted(byr.items())]))
    print(f"\nOverall: {summ(all_of(g))}. The gap grows with r_max because every copy is padded to r_max and "
          "each rank present in the batch reads its own copy. The slot cost (7–9 adapter slots per Matryoshka "
          "adapter instead of 1) holds whatever the speed.\n")
    print("For reference, the same comparison with our kernels against B3 (same run):\n")
    gr1 = mixed_groups(ice, "rf1_fused", "b3_vllm", "sorted")
    gr2 = mixed_groups(ice, MAIN, "b3_vllm", "sorted")
    print(table(["Step type", "Budget"] + [f"RF1 vs B3, r_max {r}" for r in (64, 128, 256)]
                + [f"RF2 Sorted + Buckets vs B3, r_max {r}" for r in (64, 128, 256)],
                step_rows([gr1, gr2], [64, 128, 256])))
    print()


def section_rf1(cur, mix):
    print("## 2. B1 vs RF1: RF1 is a competitive Triton kernel\n")
    print("RF1 is B1's computation in two Triton kernels (split-K shrink; combine + mask + expand + add). "
          "It does not skip ranks: every token runs at the batch's max-rank width. "
          "**Speedup = B1 time / RF1 time.**\n")
    print("### Curated prefill and decode mixes (15 Nov, 198 workloads)\n")
    g = curated_groups(cur, "rf1_fused", "b1_padded", "sorted")
    print(table(["r_max, phase", "RF1 vs B1"], phase_rows([g])))
    print(f"\nOverall: {summ(all_of(g))}.\n")
    print("### Mixed (chunked-prefill) steps (27 Nov, 176 workloads, random order)\n")
    gm = mixed_groups(mix, "rf1_fused", "b1_padded", "random")
    print(table(["Step type", "Budget", "r_max 128", "r_max 256"], step_rows([gm], [128, 256])))
    print(f"\nOverall: {summ(all_of(gm))}.\n")
    print("RF1 is 1.4–1.8× faster than B1 at r_max 64 and 128. At r_max 256 it is about even with B1 or "
          "slower: at full width there is nothing left for fusion to save, which is the room rank skipping "
          "goes after.\n")


def section_rf2(cur, mix):
    print("## 3. RF1 vs RF2: rank skipping on the same base kernels\n")
    print("Every RF2 variant uses RF1's kernels. They differ in how they find the tokens of each rank bucket "
          "(**Sorted**: the batch is physically sorted by rank; **Index**: tokens in any order plus a "
          "rank-sorted index list) and in whether each bucket gets its own RF1 launch at exactly its width "
          "(**+ Buckets**) or one kernel picks the width per token block at run time. "
          "**Speedup = RF1 time / RF2 time.**\n")
    print(table(["Slide name", "Code name", "Tokens", "Launch"], [
        ["RF2 Sorted", "`rf2_segment`", "physically sorted", "one kernel, width picked per block"],
        ["**RF2 Sorted + Buckets** (main)", "`rf2_ranges`", "physically sorted", "one RF1 launch per bucket"],
        ["RF2 Index", "`rf2_index`", "any order + index list", "one kernel, width picked per block"],
        ["RF2 Index + Buckets", "`rf2_bucketed_tuned`", "any order + per-bucket index lists",
         "one RF1 launch per bucket"]]))
    print("\n### Main kernel (RF2 Sorted + Buckets): rank skipping vs fusion\n")
    print("Curated prefill and decode mixes (15 Nov). The three columns split RF2 vs B1 into its two parts: "
          "RF1 vs B1 (fusion) × RF2 vs RF1 (rank skipping).\n")
    g_rb = curated_groups(cur, MAIN, "b1_padded", "sorted")
    g_rr = curated_groups(cur, MAIN, "rf1_fused", "sorted")
    g_1b = curated_groups(cur, "rf1_fused", "b1_padded", "sorted")
    print(table(["r_max, phase", "RF1 vs B1 (fusion)", "RF2 vs RF1 (rank skipping)", "RF2 vs B1 (both)"],
                phase_rows([g_1b, g_rr, g_rb])))
    print(f"\nOverall: RF2 vs RF1 {summ(all_of(g_rr))}; RF2 vs B1 {summ(all_of(g_rb))}.\n")
    print("Mixed (chunked-prefill) steps (27 Nov), sorted order:\n")
    m_1b = mixed_groups(mix, "rf1_fused", "b1_padded", "sorted")
    m_rr = mixed_groups(mix, MAIN, "rf1_fused", "sorted")
    m_rb = mixed_groups(mix, MAIN, "b1_padded", "sorted")
    print(table(["Step type", "Budget", "RF1 vs B1, 128", "RF1 vs B1, 256", "RF2 vs RF1, 128",
                 "RF2 vs RF1, 256", "RF2 vs B1, 128", "RF2 vs B1, 256"],
                step_rows([m_1b, m_rr, m_rb], [128, 256])))
    print(f"\nOverall: RF2 vs RF1 {summ(all_of(m_rr))}; RF2 vs B1 {summ(all_of(m_rb))}.\n")
    bp = mixed_groups(mix, MAIN, "b1_padded", "sorted", by=("r_max", "prefill_dist"))
    print("RF2 Sorted + Buckets vs B1 on mixed steps, by the prompts' rank mix (the decodes always use "
          "`skew_low` or `zipf_1`):\n")
    print(table(["r_max", "Prompt ranks", "RF2 vs B1"],
                [[k[0], {"same": "same mix as the decodes", "skew_high": "`skew_high`",
                         "all_max": "all at r_max"}[k[1]], summ(v)]
                 for k, v in sorted(bp.items(), key=lambda kv: (kv[0][0], ["same", "skew_high", "all_max"].index(kv[0][1])))]))
    print()
    print("### All four RF2 variants vs RF1\n")
    print("Each variant on the order its assumption needs (Sorted variants on sorted rows, Index variants on "
          "random rows). RF2 Index + Buckets builds its own per-bucket lists, so it does not depend on order; "
          "in the curated sweep it is the median over both orders, as in the 15 Nov summary.\n")
    head = ["r_max, phase"] + [n for n, _, _ in RF2]
    print("Curated prefill and decode mixes (15 Nov):\n")
    print(table(head, phase_rows([curated_groups(cur, c, "rf1_fused", o) for _, c, o in RF2])))
    print("\nMixed (chunked-prefill) steps (27 Nov), all step types per r_max:\n")
    cols = [mixed_groups(mix, c, "rf1_fused", o, by=("r_max",)) for _, c, o in RF2]
    print(table(["r_max"] + [n for n, _, _ in RF2],
                [[rm] + [summ(g[(rm,)]) for g in cols] for rm in (128, 256)]))
    print("\nThe same variants against B1:\n")
    print("Curated (15 Nov):\n")
    print(table(head, phase_rows([curated_groups(cur, c, "b1_padded", o) for _, c, o in RF2])))
    print("\nMixed (27 Nov):\n")
    cols = [mixed_groups(mix, c, "b1_padded", o, by=("r_max",)) for _, c, o in RF2]
    print(table(["r_max"] + [n for n, _, _ in RF2],
                [[rm] + [summ(g[(rm,)]) for g in cols] for rm in (128, 256)]))
    print()


# ---------------------------------------------------------------- appendix

def fmt(x):
    return f"{x:.1f}"


def appendix_curated(cur):
    print("### A1. Curated prefill and decode mixes, every workload (15 Nov)\n")
    print("Times in µs. Each RF2 variant on its own order (Sorted variants sorted, Index variants random); "
          "RF1, B1 and RF2 Index + Buckets are the median over both orders. The last three columns are "
          "for the main kernel (RF2 Sorted + Buckets). Mixes: `low_frac_N` = N% of tokens at rank 1, the "
          "rest at r_max (`low_frac_100` = one request at r_max); `skew_low`, `zipf_1`, `zipf_2` are sampled "
          "mixes with 78%, 81% and 95% of tokens in bucket 16.\n")
    head = ["Mix", "B1", "RF1"] + [n for n, _, _ in RF2] + ["RF1 / B1 speedup", "RF2 / RF1 speedup",
                                                            "RF2 / B1 speedup"]
    groups = defaultdict(list)
    for k, o in cur.items():
        groups[(k[0], k[4] == 1, k[3], k[4], k[1])].append((k, o))
    for gk in sorted(groups, key=lambda g: (g[0], g[1], g[2] * g[3], g[2], g[4])):
        rm, dec, nreq, tpr, sweep = gk
        tokens = nreq * tpr
        what = f"{nreq} decode requests" if dec else f"{nreq} requests × {tpr} tokens"
        print(f"**r_max {rm}, {'decode' if dec else 'prefill'}, {tokens} tokens** ({what}; `{sweep}`)\n")
        rows = []
        for k, o in sorted(groups[gk], key=lambda kv: MIX_ORDER.index(kv[0][2])):
            b1, r1 = cur_time(o, "b1_padded", "sorted"), cur_time(o, "rf1_fused", "sorted")
            ts = [cur_time(o, c, ord_) for _, c, ord_ in RF2]
            rmain = cur_time(o, MAIN, "sorted")
            rows.append([k[2], fmt(b1), fmt(r1)] + [fmt(t) for t in ts]
                        + [f"{b1 / r1:.2f}×", f"{r1 / rmain:.2f}×", f"{b1 / rmain:.2f}×"])
        print(table(head, rows))
        print()


def appendix_mixed(mix):
    print("### A2. Mixed (chunked-prefill) steps, every workload (27 Nov)\n")
    print("Times in µs. Sorted variants on sorted rows; RF1, B1 and the Index variants on random rows "
          "(RF1 and B1 do not depend on order). Speedups are for the main kernel (RF2 Sorted + Buckets), "
          "each within the sorted row.\n")
    head = ["Decodes", "Decode mix", "Prompt mix", "Lengths", "B1", "RF1"] + [n for n, _, _ in RF2] + [
        "RF1 / B1 speedup", "RF2 / RF1 speedup", "RF2 / B1 speedup"]
    by = defaultdict(list)
    for k, m in w_items(mix):
        a = mattrs(k)
        by[(a["r_max"], a["step"], a["budget"])].append(k)
    for gk in sorted(by, key=lambda g: (g[0],) + step_key(g[1:])):
        rm, st, bud = gk
        print(f"**r_max {rm}, {STEP_NAME[st]}, budget {bud}**\n")
        rows = []
        keys = sorted({k[:5] for k in by[gk]},
                      key=lambda k: (int(k[2]), k[3], ["", "skew_high", "all_max"].index(k[4]), k[1]))
        for base in keys:
            s, r = mix.get(base + ("sorted",)), mix.get(base + ("random",))
            if not s or not r:
                continue
            ts = [(s if o == "sorted" else r)[c] for _, c, o in RF2]
            rows.append([base[2], base[3], base[4] or "same", base[1] or "–", fmt(r["b1_padded"]),
                         fmt(r["rf1_fused"])] + [fmt(t) for t in ts]
                        + [f"{r['b1_padded'] / r['rf1_fused']:.2f}×", f"{s['rf1_fused'] / s[MAIN]:.2f}×",
                           f"{s['b1_padded'] / s[MAIN]:.2f}×"])
        print(table(head, rows))
        print()


def w_items(w):
    return sorted(w.items())


def appendix_b3(ice):
    print("### A3. B1 vs B3, every workload (Pratham's ICE run, sorted order)\n")
    print("Times in µs. Speedup columns: B3 time / B1 time, and B3 time / kernel time for RF1 and the main "
          "RF2 kernel.\n")
    head = ["Decodes", "Decode mix", "Prompt mix", "Lengths", "B3", "B1", "RF1", "RF2 Sorted + Buckets",
            "B1 vs B3", "RF1 vs B3", "RF2 vs B3"]
    by = defaultdict(list)
    for k, m in w_items(ice):
        a = mattrs(k)
        if a["request_order"] == "sorted" and "b3_vllm" in m:
            by[(a["r_max"], a["step"], a["budget"])].append((k, m))
    for gk in sorted(by, key=lambda g: (g[0],) + step_key(g[1:])):
        rm, st, bud = gk
        print(f"**r_max {rm}, {STEP_NAME[st]}, budget {bud}**\n")
        rows = []
        for k, m in sorted(by[gk], key=lambda km: (int(km[0][2]), km[0][3],
                                                   ["", "skew_high", "all_max"].index(km[0][4]), km[0][1])):
            b3 = m["b3_vllm"]
            rows.append([k[2], k[3], k[4] or "same", k[1] or "–", fmt(b3), fmt(m["b1_padded"]),
                         fmt(m["rf1_fused"]), fmt(m[MAIN]), f"{b3 / m['b1_padded']:.2f}×",
                         f"{b3 / m['rf1_fused']:.2f}×", f"{b3 / m[MAIN]:.2f}×"])
        print(table(head, rows))
        print()


def main():
    cur, mix, ice = load_curated(), load_mixed(), load_ice()
    print("# Presentation tables: B1 vs B3, B1 vs RF1, RF1 vs RF2\n")
    print("Generated by `python analysis/presentation_tables.py`. All runs: A100 80GB PCIe, one 4096 × 4096 "
          "fp16 layer, add mode, CUDA-graph timing, L2 flushed, median over 3 seeds. Speedups are geomeans "
          "over workloads, written `geomean (wins/n)`; a win is more than 2% faster, a loss more than 2% "
          "slower. Sources: curated prefill / decode mixes from 15 Nov (`results/a100_2026-11-15/`), mixed "
          "chunked-prefill steps from 27 Nov (`results/a100_2026-11-27_mixed/`), and B3 from Pratham's ICE "
          "run of the mixed grid (`results/a100_2026-11-23_mixed/` on `pratham/newmultiadapter`). Host time "
          "to build each kernel's plan or sort is not included, and the RF2 variants assume the scheduler "
          "provides the sorted batch or index list.\n")
    section_b3(ice)
    section_rf1(cur, mix)
    section_rf2(cur, mix)
    print("---\n\n## Appendix: every workload\n")
    appendix_curated(cur)
    appendix_mixed(mix)
    appendix_b3(ice)


if __name__ == "__main__":
    sys.exit(main())
