# PACE ICE job scripts for superseded experiments

Submit them from the repo root, as before (for example, `sbatch scripts/ice/ablations/phase2_j2_sweep.sbatch`).

| Scripts | Experiment | Results |
|---|---|---|
| `multi_adapter_*`, `phase1b_verify.sbatch`, `phase2_j2..j6_*.sbatch` | H200 multi-adapter evaluation of the old `rankfuse_ma` kernels: sweep, Nsight, H2D, simulator, tables | `results/ablations/h200_2026-11-1{1,2}_multi_adapter` |
| `profile_all.sh`, `profile_stage.sbatch`, `profile_cpu.sbatch`, `setup_cpu.sbatch` | RF1/RF2 component-profiling chain | `results/ablations/h200_ice_2026-11-01` |
