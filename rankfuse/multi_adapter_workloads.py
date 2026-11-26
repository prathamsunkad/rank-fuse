"""Reproducible workload metadata shared by the multi-adapter sweep and NCU."""

from __future__ import annotations

import hashlib
import random

import torch

from rankfuse.workloads import default_tiers


def case_seed(seed: int, phase: str, tokens: int, adapters: int, mix: str, popularity: str) -> int:
    key = f"{seed}:{phase}:{tokens}:{adapters}:{mix}:{popularity}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)


def make_metadata(phase: str, tokens: int, adapters: int, mix: str, popularity: str,
                  r_max: int = 64, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return CPU ranks, adapter IDs, and a stable seed for this case.

    Tokens share an adapter within each prefill group, matching the sweep's
    existing model. Ranks are independently sampled per token in both phases.
    """
    if phase not in {"decode", "prefill"} or tokens < 1 or adapters < 1:
        raise ValueError("invalid phase, token count, or adapter count")
    if popularity not in {"uniform", "zipf"}:
        raise ValueError("unknown adapter popularity")
    derived_seed = case_seed(seed, phase, tokens, adapters, mix, popularity)
    rng = random.Random(derived_seed)
    if mix == "all-8":
        ranks = [8] * tokens
    elif mix == "all-64":
        ranks = [64] * tokens
    elif mix == "mostly_low":
        ranks = [8 if rng.random() < 0.8 else 64 for _ in range(tokens)]
    elif mix == "uniform":
        tiers = default_tiers(r_max)
        ranks = [rng.choice(tiers) for _ in range(tokens)]
    else:
        raise ValueError("unknown rank mix")
    if max(ranks) > r_max:
        raise ValueError("rank mix exceeds r_max")

    group_size = 1 if phase == "decode" else max(1, tokens // min(adapters, 16))
    weights = [1.0 / (i + 1) ** 1.2 for i in range(adapters)] if popularity == "zipf" else [1.0] * adapters
    count = (tokens + group_size - 1) // group_size
    group_ids = rng.choices(range(adapters), weights=weights, k=count) if adapters > 1 else [0] * count
    ids = [adapter for adapter in group_ids for _ in range(group_size)][:tokens]
    return torch.tensor(ranks, dtype=torch.int32), torch.tensor(ids, dtype=torch.int32), derived_seed
