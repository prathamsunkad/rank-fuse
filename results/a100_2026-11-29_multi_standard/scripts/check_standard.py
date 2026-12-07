"""Correctness of the standard-benchmark setup: every impl (RankFuse on the r_store pool, baselines on the
r_pool view) against b0_multi on the r_pool view, for fixed and mixed per-adapter ranks and Punica's dists."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_standard_sweep import RANKFUSE, adapter_ranks, assign, baseline_view, parse_rank_cfg  # noqa: E402

from rankfuse.multi import MULTI_REGISTRY, MultiWorkload, load_all, make_weights  # noqa: E402

load_all(include_slora=True)
impls = ["rf1_ma", "rf2_ma_splitk", "b1_multi", "b3_multi", "b4_multi_copies", "b4_multi_shared"]
bad = 0
for shape in [(896, 896), (3584, 512), (896, 4864)]:
    for rcfg in ["fixed_8", "fixed_16", "fixed_64", "fixed_128", "mixed_8_16_32_64", "mixed_8_16_32_64_128"]:
        r_pool = max(parse_rank_cfg(rcfg)); r_store = -(-r_pool // 16) * 16
        W = make_weights(MultiWorkload(1, 1, 256, h_in=shape[0], h_out=shape[1], r_max=r_store, seed=0, pages="shuffled"), "cuda")
        Wb = baseline_view(W, r_pool)
        ranks_of = adapter_ranks(rcfg, 256, 0)
        for dist in ["distinct", "uniform", "skewed", "identical"]:
            for req, tpr in [(1, 1), (32, 1), (4, 16)]:
                ad, _ = assign(dist, req, 0, 256)
                rep = lambda v: torch.tensor(v, dtype=torch.int32).repeat_interleave(tpr).cuda()  # noqa: E731
                ta, tr = rep(ad), rep([ranks_of[a] for a in ad])
                x = torch.randn(req * tpr, shape[0], device="cuda").half()
                ref = MULTI_REGISTRY["b0_multi"](x, Wb, ta, tr).float()
                for name in impls:
                    Wi = W if name in RANKFUSE else Wb
                    impl = MULTI_REGISTRY[name]
                    if impl.unsupported(Wi):
                        continue
                    kw = impl.prepare(x, Wi, ta, tr) if impl.prepare else {}
                    out = torch.zeros(req * tpr, shape[1], device="cuda", dtype=x.dtype)
                    impl(x, Wi, ta, tr, out=out, add=True, **kw)
                    err = (out.float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
                    if not err < 2e-2:
                        bad += 1
                        print(f"FAIL {name} {shape} {rcfg} {dist} T={req * tpr}: rel max err {err:.3g}")
print("check_standard:", "PASS" if bad == 0 else f"{bad} FAIL")
sys.exit(1 if bad else 0)
