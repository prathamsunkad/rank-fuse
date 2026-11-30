# RF2 multi-adapter kernels

`rf2_ma_flat` and `rf2_ma` use the existing multi-adapter split-K kernels,
launched at the rank width of each planned bucket. The paged path uses the
same page pool and page table as `rf1_ma`. Both take the same shared
rank-indexed scale table as RF1; adapter-specific scale tables are not supported.

Create a `MultiAdapterPlan(adapter_ids, token_ranks, r_max, strategy)` once per
step and pass it as `plan` to each layer. Planning copies metadata to the CPU;
prepare it before CUDA graph capture. The plan fixes adapter assignments and
bucket membership. Rebuild it if an adapter changes or a token rank exceeds
its planned bucket width. Ranks may otherwise change within that width.

Strategies: `segment` forms tiles from contiguous adapter runs; `index` sorts
each adapter's tokens by rank before tiling; `bucketed` groups by adapter and
rank bucket; `ranges` requires input sorted by adapter and rank bucket. All
four gather and scatter rows and launch buckets sequentially. Consequently,
they have different overheads from the single-adapter RF2 kernels, and the
shared RF1 scratch buffers must not be used concurrently on different streams.
The rank-zero path writes zero or preserves the output when adding.

Run correctness tests with `sbatch scripts/ice/multi_adapter_test.sbatch`.
The `b4_ma_copies` and `b4_ma_shared` CUDA paths use the vendored native
S-LoRA BGMV extension from Pratham's branch (S-LoRA commit `c1ddf48`), built
at first use. Copies store each active adapter/rank pair rounded to a multiple
of eight; shared stores one set of weights per adapter. The extension needs an
nvcc matching PyTorch's CUDA major version, and the current multi-adapter
wrapper supports fp16/bf16, compiled hidden sizes, and r_max up to 64. On CPU,
the wrappers use the FP32 reference, not the native kernel. The BGMV prefill
rows measure S-LoRA's decode kernel on prompt-sized batches; they are not
S-LoRA's separate prompt kernel.

After committing the changes, run one smoke sweep per strategy:

```bash
sbatch --export=ALL,MODE=smoke,RF2_STRATEGY=bucketed scripts/ice/multi_adapter_sweep.sbatch
sbatch --export=ALL,MODE=smoke,RF2_STRATEGY=ranges scripts/ice/multi_adapter_sweep.sbatch
```

For full sweeps use the same commands without `MODE=smoke`. Each job has a
340-minute internal time budget; inspect its log for a budget stop and the CSV
for errors before claiming the full grid completed. The sweep records plan preparation
time separately from graph replay time. RF2's `rows_read` is -1 because the
existing RF1 row estimate does not represent bucketed execution; use NCU for
measured traffic. Results default to a new per-job directory or CSV so existing
measurements are preserved. The NCU driver accepts `--rf2-strategy` directly.

The sweep and NCU driver share deterministic workload generation. For the
same phase, dimensions, rank mix, popularity and seed, they use the same input,
adapter assignments and ranks. The sampling changed from earlier sweep runs;
their CSVs cannot reconstruct these new batches by seed alone. Prefill groups
share an adapter, but ranks are independently sampled per token. The NCU job
profiles the representative cases in `bench/configs/multi_adapter_ncu_cases.txt`:
three decode cases and mixed-rank and all-64 prefill cases. Submit one job per
implementation, for example:

```bash
sbatch --export=ALL,IMPL=rf2_ma scripts/ice/multi_adapter_ncu.sbatch
sbatch --export=ALL,IMPL=rf2_ma_flat scripts/ice/multi_adapter_ncu.sbatch
sbatch --export=ALL,IMPL=rf1_ma scripts/ice/multi_adapter_ncu.sbatch
sbatch --export=ALL,IMPL=rf1_ma_flat scripts/ice/multi_adapter_ncu.sbatch
sbatch --export=ALL,IMPL=b3_ma scripts/ice/multi_adapter_ncu.sbatch
sbatch --export=ALL,IMPL=b4_ma_copies scripts/ice/multi_adapter_ncu.sbatch
```

Optional exports `SEED`, `RF2_STRATEGY`, and `CASE_FILE` choose the same seed,
strategy, and cases used in the sweep. Each job profiles a warmed eager call;
NCU provides per-kernel counters, while sweep graph replay is the latency
measurement. The Slurm script snapshots a committed checkout and writes reports
to a unique `results/rf2_multi_adapter/ncu-<jobid>/` directory.

The graph captures a particular plan and bucket layout. Build and capture a new
plan when the batch's adapter assignments or required bucket widths change.
