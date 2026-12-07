"""Is this GPU healthy enough to benchmark on? (The 25 Nov H200 node ran ~3x slow.)

    python bench/e2e/node_check.py <out.json>     # exit 3 if the node is below MIN_FRACTION of spec

Measures bf16 GEMM throughput (8192^3, cuBLAS) and device-to-device copy bandwidth (1 GiB), and
compares them with conservative per-GPU references measured-achievable, not datasheet peaks:

    GPU        bf16 TFLOP/s   copy GB/s (read + write)
    H100 SXM   600            2600
    H200       600            3600
    A100 40GB  230            1150
    L40S       250            650

Also records `nvidia-smi -q -d CLOCK,PERFORMANCE,POWER` (throttle reasons, clocks, power cap).
"""

import json
import subprocess
import sys
import time

import torch

REF = {"H100": (600, 2600), "H200": (600, 3600), "A100": (230, 1150), "L40S": (250, 650)}
MIN_FRACTION = 0.7


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / 1e3 / reps


def main():
    out = sys.argv[1]
    name = torch.cuda.get_device_name(0)
    n = 8192
    x = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    t_mm = timed(lambda: x @ y, 50)
    tflops = 2 * n**3 / t_mm / 1e12
    src = torch.empty(1 << 29, device="cuda", dtype=torch.float16)   # 1 GiB
    dst = torch.empty_like(src)
    t_cp = timed(lambda: dst.copy_(src), 50)
    gbs = 2 * src.numel() * 2 / t_cp / 1e9
    key = next((k for k in REF if k in name), None)
    ref = REF.get(key)
    frac = None if ref is None else min(tflops / ref[0], gbs / ref[1])
    smi = subprocess.run(["nvidia-smi", "-q", "-d", "CLOCK,PERFORMANCE,POWER"], capture_output=True, text=True).stdout
    res = dict(gpu=name, bf16_tflops=round(tflops, 1), copy_gbs=round(gbs, 1), ref=ref, fraction=frac,
               ok=frac is None or frac >= MIN_FRACTION, time=time.strftime("%F %T"), nvidia_smi=smi)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "nvidia_smi"}), flush=True)
    sys.exit(0 if res["ok"] else 3)


if __name__ == "__main__":
    main()
