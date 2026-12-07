# Analysis scripts for superseded results

| Script | Builds |
|---|---|
| `rf2_eval.py` | The 5 Nov RF2 reports (`results/ablations/a100_2026-11-05/REPORT_*.md`): the cost of the RF2 path, skipping alone, net gain |
| `profile_plots.py` | Tables and figures of the H200 profiling study (`results/ablations/h200_ice_2026-11-01`) |

The final tables are built by `analysis/order_tables.py` / `raw_tables.py` (15 Nov kernel sweeps) and `analysis/mixed_tables.py` (mixed batching).
