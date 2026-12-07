"""Adapter-traffic counters for serving benchmarks (RANKFUSE_STATS_FILE=<path>): stock vLLM and RankFuse.

Installed from vllm_plugin.register() whenever RANKFUSE_STATS_FILE is set, with or without RankFuse
(RANKFUSE_VLLM=0 runs stock vLLM with these counters only; nothing on the compute path changes). It
wraps, after any RankFuse patches:

    WorkerLoRAManager._load_adapter     adapter loads from disk into the CPU cache (count, seconds)
    LoRAModelManager.activate_adapter   GPU slot loads (vLLM slots: stock and RankFuse dense)
    GPUModelRunner.execute_model        steps; the first call starts a daemon thread that writes the
                                        counters to the file every RANKFUSE_STATS_INTERVAL s (default
                                        1; atomic rename), also while the engine is idle, and at exit

With RankFuse paging, the file also carries the pager's PagingStats (page loads, evictions, bytes
copied, ...), its trimmed-page count and occupancy, the scheduler's budget skips / cold deferrals /
prefetches (vllm_multi.SCHED_STATS) and the plugin's registered / unregistered counts.
The benchmark client reads the file before and after each rate point and reports the difference.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time

_INSTALLED = False
COUNTS = {"steps": 0, "disk_loads": 0, "disk_load_s": 0.0, "slot_loads": 0, "slot_load_s": 0.0}
_STATE = {"am": None, "thread": False}


def _snapshot() -> dict:
    out = dict(COUNTS, t=time.time(), pid=os.getpid())
    am = _STATE["am"]
    pager = getattr(am, "_rf_pager", None) if am is not None else None
    if am is not None and hasattr(am, "_rf_stats"):
        out["plugin"] = dict(am._rf_stats)
    if pager is not None:
        st = pager.stats
        out["paging"] = {k: getattr(st, k) for k in st.__dataclass_fields__}
        out["paging"]["trimmed"] = getattr(pager, "stats_trimmed", 0)
        out["paging"]["frames"] = int(getattr(pager, "usable_frames", 0) or 0)
        try:
            out["paging"]["free_frames"] = int(pager.pool.free_pages())
        except Exception:  # noqa: BLE001 - attribute names differ across pool versions
            pass
        try:
            from rankfuse.integration import vllm_multi

            out["sched"] = dict(vllm_multi.SCHED_STATS)
        except Exception:  # noqa: BLE001
            pass
    return out


def dump(force: bool = False) -> None:
    path = os.environ.get("RANKFUSE_STATS_FILE")
    if not path:
        return
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(_snapshot(), f)
    os.replace(tmp, path)


def _loop() -> None:
    interval = float(os.environ.get("RANKFUSE_STATS_INTERVAL", "1"))
    while True:
        try:
            dump()
        except Exception:  # noqa: BLE001 - a missed snapshot is not fatal
            pass
        time.sleep(interval)


def install() -> bool:
    global _INSTALLED
    if _INSTALLED or not os.environ.get("RANKFUSE_STATS_FILE"):
        return _INSTALLED
    from vllm.lora import model_manager as mm
    from vllm.lora import worker_manager as wm
    from vllm.v1.worker.gpu import model_runner as v2_runner

    orig_load = wm.WorkerLoRAManager._load_adapter

    def _load_adapter(self, lora_request):
        t = time.perf_counter()
        out = orig_load(self, lora_request)
        COUNTS["disk_loads"] += 1
        COUNTS["disk_load_s"] += time.perf_counter() - t
        return out

    wm.WorkerLoRAManager._load_adapter = _load_adapter

    orig_activate = mm.LoRAModelManager.activate_adapter

    def activate_adapter(self, lora_id):
        t = time.perf_counter()
        out = orig_activate(self, lora_id)
        if out:
            COUNTS["slot_loads"] += 1
            COUNTS["slot_load_s"] += time.perf_counter() - t   # host time (copies are async on the stream)
        return out

    mm.LoRAModelManager.activate_adapter = activate_adapter

    orig_execute = v2_runner.GPUModelRunner.execute_model

    def execute_model(self, *args, **kwargs):
        out = orig_execute(self, *args, **kwargs)
        COUNTS["steps"] += 1
        if _STATE["am"] is None:
            _STATE["am"] = getattr(getattr(self, "lora_manager", None), "_adapter_manager", None)
        if not _STATE["thread"]:
            _STATE["thread"] = True
            threading.Thread(target=_loop, name="rankfuse-serve-stats", daemon=True).start()
        return out

    v2_runner.GPUModelRunner.execute_model = execute_model
    atexit.register(dump, True)
    _INSTALLED = True
    return True
