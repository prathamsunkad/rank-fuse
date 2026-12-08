"""Small helpers shared by the examples (not part of the library)."""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))  # bench/run_sweep.py: the CUDA-graph timer the paper's sweeps use


def require_cuda() -> None:
    if not torch.cuda.is_available():
        sys.exit("This example needs a CUDA GPU (the kernels are Triton). See examples/README.md.")
    print(f"GPU: {torch.cuda.get_device_name()}")


def graph_us(fn, args=(), kwargs=None, reps: int = 7, replays: int = 20) -> float:
    """Median GPU time in microseconds of fn(*args, **kwargs): captured once in a CUDA graph and
    replayed, with the L2 cache flushed before each repetition (bench/run_sweep.py, --timing graph)."""
    from run_sweep import time_graph

    times = time_graph(fn, args, kwargs or {}, warmup=3, reps=reps, replays=replays, flush_l2=True)
    return statistics.median(times)


def max_err(got: torch.Tensor, want: torch.Tensor) -> float:
    return (got.float() - want.float()).abs().max().item()


def table(rows: list[list], header: list[str]) -> str:
    cols = list(zip(header, *rows))
    widths = [max(len(str(c)) for c in col) for col in cols]
    line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths))  # noqa: E731
    return "\n".join([line(header), line(["-" * w for w in widths])] + [line(r) for r in rows])
