"""Exercise the actual vLLM and S-LoRA CUDA operators used by the sweep."""

import pytest
import torch

from rankfuse.baselines.multi import (
    b0_ma, b3_ma, b4_ma_copies, b4_ma_shared,
    prepare_b3_ma, prepare_b4_ma_copies, prepare_b4_ma_shared,
)
from rankfuse.interface import MatryoshkaLoRA

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("kind", ["vllm", "slora_copies", "slora_shared"])
def test_external_multi_adapter_gpu_and_graph(kind):
    torch.manual_seed(7)
    h, r_max = 128, 32
    adapters = [MatryoshkaLoRA(torch.randn(r_max, h, device="cuda", dtype=torch.float16) / 16,
                               torch.randn(r_max, h, device="cuda", dtype=torch.float16) / 8,
                               {8: 0.5, 16: 0.75}) for _ in range(2)]
    x = torch.randn(7, h, device="cuda", dtype=torch.float16)
    ids = torch.tensor([0, 1, 0, 1, 1, 0, 1], device="cuda", dtype=torch.int32)
    ranks = torch.tensor([0, 1, 8, 16, 32, 8, 16], device="cuda", dtype=torch.int32)
    ref = b0_ma(x, adapters, ids, ranks)
    if kind == "vllm":
        prepared = prepare_b3_ma(x, adapters, ids, ranks)
        assert prepared["args"] is not None, "vLLM CUDA operators were not prepared"
        fn = b3_ma
    elif kind == "slora_copies":
        prepared = prepare_b4_ma_copies(x, adapters, ids, ranks)
        assert "native_pool" in prepared
        # Present pairs use rank rounded to eight plus one safe zero row.
        assert prepared["native_pool"].A.shape[0] == 1 + sum((r + 7) // 8 * 8 for r in (1, 8, 16, 32))
        fn = b4_ma_copies
    else:
        prepared = prepare_b4_ma_shared(x, adapters, ranks)
        assert "native_pool" in prepared
        fn = b4_ma_shared

    out = torch.empty_like(ref)
    def run():
        return fn(x, adapters, ids, ranks, prepared=prepared, out=out)
    run()
    assert torch.allclose(out, ref, atol=0.03, rtol=0.03)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    x.copy_(torch.randn_like(x))
    graph.replay()
    assert torch.allclose(out, b0_ma(x, adapters, ids, ranks), atol=0.03, rtol=0.03)
    initial = torch.randn_like(out)
    out.copy_(initial)
    fn(x, adapters, ids, ranks, prepared=prepared, out=out, add=True)
    assert torch.allclose(out, initial + b0_ma(x, adapters, ids, ranks), atol=0.03, rtol=0.03)
