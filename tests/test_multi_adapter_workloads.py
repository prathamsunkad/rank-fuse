import torch

from rankfuse.multi_adapter_workloads import case_seed, make_metadata


def test_workload_reproducible_independent_of_call_order():
    args = ("prefill", 1024, 16, "mostly_low", "uniform")
    ranks, ids, seed = make_metadata(*args, seed=42)
    make_metadata("decode", 32, 16, "uniform", "zipf", seed=42)
    again_ranks, again_ids, again_seed = make_metadata(*args, seed=42)
    assert seed == again_seed == case_seed(42, *args)
    assert torch.equal(ranks, again_ranks)
    assert torch.equal(ids, again_ids)
    assert set(ranks.tolist()) == {8, 64}
    assert all(torch.unique(ids[i:i + 64]).numel() == 1 for i in range(0, 1024, 64))


def test_case_seed_distinguishes_phases_and_inputs():
    assert case_seed(42, "decode", 128, 16, "mostly_low", "uniform") != case_seed(
        42, "prefill", 128, 16, "mostly_low", "uniform"
    )
    assert case_seed(42, "decode", 128, 16, "mostly_low", "uniform") != case_seed(
        43, "decode", 128, 16, "mostly_low", "uniform"
    )
