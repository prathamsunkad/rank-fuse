# Baselines not in the final results

The final baselines stay in `rankfuse/baselines/`:
- B1 (`padded.py`, `padded_multi.py`);
- B3, stock vLLM kernels (`vllm_ops.py`, `vllm_ops_multi.py`);
- B4, S-LoRA bgmv (`slora_bgmv*.py`, `slora_ext/`);
- the multi-adapter oracle (`reference_multi.py`).

| File | What it is | Why it isn't final |
|---|---|---|
| `grouped.py` | B2: one matmul pair per rank group | Only in the October H200/A100 tables (`results/ablations/`). The final kernel sweeps compare against B1/B3/B4. Still registered (`b2_grouped`, `b2_grouped_graphed`). |
| `multi.py` | `b0_ma`, `b1_ma`, `b1_ma_padded`, `b4_ma_*`: the first multi-adapter baselines | Replaced by `padded_multi.py`, `reference_multi.py`, `vllm_ops_multi.py` and `slora_bgmv_multi.py` (registered in `rankfuse/multi.py`). Used only with `rankfuse/kernels/ablations/rankfuse_ma.py`. |
