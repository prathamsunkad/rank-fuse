"""Client for example 4: requests that each pick an adapter and a rank (OpenAI-compatible API).

    python examples/04_client.py --port 8011

The rank travels in vLLM's `vllm_xargs` field: {"matryoshka_rank": 32}. "auto" leaves the choice to
the server's rank policy (rankfuse/integration/rank_policy.py); "full" (or no field) means r_max.
The rank is fixed when the request is admitted (rankfuse/integration/frontend.py). Standard library
only, so it runs anywhere.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

REQUESTS = [  # (adapter, rank)
    (0, 8), (0, 64), (1, 32), (2, 8), (3, 64), (1, "full"),
]
PROMPT = "List three uses of low-rank adapters in language models:"


def complete(port: int, adapter: int, rank, max_tokens: int) -> tuple[str, float]:
    body = {"model": f"matryoshka-{adapter}", "prompt": PROMPT, "max_tokens": max_tokens, "temperature": 0.0,
            "vllm_xargs": {"matryoshka_rank": rank}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.load(r)
    return out["choices"][0]["text"], (time.perf_counter() - t0) * 1e3


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--max-tokens", type=int, default=32)
    a = p.parse_args()
    for adapter, rank in REQUESTS:
        text, ms = complete(a.port, adapter, rank, a.max_tokens)
        print(f"adapter {adapter}  rank {str(rank):>4}  {ms:7.1f} ms  {text.strip()[:70]!r}")


if __name__ == "__main__":
    main()
