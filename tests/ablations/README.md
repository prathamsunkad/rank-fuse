# Tests of ablation-only code

| Test | Covers |
|---|---|
| `test_multi_adapter.py` | The old multi-adapter kernels (`rankfuse/kernels/ablations/rankfuse_ma.py`) and baselines (`rankfuse/baselines/ablations/multi.py`) |

pytest still collects this folder (`testpaths = ["tests"]`). To run only the final code's tests:
`pytest --ignore=tests/ablations`.

`tests/test_correctness.py` and `tests/test_kernel_features.py` also cover the ablation kernels that
are still registered (`rf1_masked`, `rf2_segment`, `rf2_bucketed`, ...). They stay in `tests/` because
they mostly test the final kernels.
