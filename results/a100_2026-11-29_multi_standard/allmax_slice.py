"""The fixed-rank slice of the final Matryoshka sweep: rank mix all_max (every request at r_max, so each
adapter is used at one fixed rank = r_max), from ../a100_2026-11-27_multi_final/raw/. Writes
tables/A1_allmax_*.{md,csv} and ALLMAX.md.

    python3 allmax_slice.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "a100_2026-11-27_multi_final"))
import compare as C  # noqa: E402  (load, gm, q, summ, write)

C.TABLES = HERE / "tables"
BASES = ["b3_multi", "b4_multi_copies", "b4_multi_shared", "b1_multi"]
OURS = ["rf1_ma", "rf2_ma_splitk"]


def main() -> None:
    idx = C.load(HERE.parent / "a100_2026-11-27_multi_final" / "raw")
    idx = {k: v for k, v in idx.items() if k[7] == "all_max"}
    phase = lambda k: "decode" if k[3].startswith("decode") else "prefill"  # noqa: E731
    parts = []

    body = []
    for R in C.RMAX:
        for ph in ("decode", "prefill"):
            for base in BASES:
                row = [R, ph, base]
                for impl in OURS:
                    xs = [x for k, x in C.pairs(idx, base, impl, lambda k: k[0] == R and phase(k) == ph)]
                    s = C.summ(xs)
                    row += [s[0], s[1]]
                body.append(row)
    C.write("A1_allmax_headline", "A1. Fixed rank per adapter (all_max slice of the final sweep): speedup vs baselines",
            "Every request at r_max, so each adapter runs at one fixed rank = r_max. time(baseline) / time(impl), gmean "
            "(min-max) over 9 shapes x 5 adapter counts x 2 popularities x 7 token counts x 3 seeds; slower = speedup < 0.95x.",
            ["r_max", "phase", "baseline", "rf1_ma", "slower", "rf2_ma_splitk", "slower"], body, parts)

    body = []
    for R in C.RMAX:
        for ph in ("decode", "prefill"):
            for n in C.ADAPTERS:
                row = [R, ph, n]
                for base in BASES:
                    for impl in OURS:
                        xs = [x for k, x in C.pairs(idx, base, impl, lambda k: k[0] == R and phase(k) == ph and k[4] == n)]
                        s = C.summ(xs)
                        row.append(f"{s[0].split(' ')[0]} [{s[1]}]" if xs else "-")
                body.append(row)
    C.write("A2_allmax_by_adapters", "A2. Fixed rank per adapter (all_max): speedup by adapter count",
            "gmean speedup [batches < 0.95x / batches].",
            ["r_max", "phase", "adapters"] + [f"{i} vs {b}" for b in BASES for i in OURS], body, parts)

    body = []
    for R in C.RMAX:
        for label in ["decode-1", "decode-8", "decode-32", "decode-128", "decode-256", "prefill-2048", "prefill-8192"]:
            row = [R, label]
            for base in BASES:
                xs = [x for k, x in C.pairs(idx, base, "rf2_ma_splitk", lambda k: k[0] == R and k[3] == label)]
                s = C.summ(xs)
                row.append(f"{s[0].split(' ')[0]} [{s[1]}]" if xs else "-")
            body.append(row)
    C.write("A3_allmax_by_tokens", "A3. Fixed rank per adapter (all_max): rf2_ma_splitk speedup by token count",
            "gmean speedup [batches < 0.95x / batches], all shapes, adapters and popularities.",
            ["r_max", "tokens"] + [f"vs {b}" for b in BASES], body, parts)

    (HERE / "ALLMAX.md").write_text("# Fixed-rank slice (all_max) of the final multi-adapter sweep (built by allmax_slice.py)\n\n"
                                    + "\n".join(parts))
    print("wrote", HERE / "ALLMAX.md")


if __name__ == "__main__":
    main()
