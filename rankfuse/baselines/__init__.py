"""Baselines. Importing this package registers every available implementation."""

from rankfuse.baselines import padded, vllm_ops  # noqa: F401
from rankfuse.baselines.ablations import grouped  # noqa: F401  (B2, not in the final results)
