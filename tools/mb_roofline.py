"""Empirical roofline ceilings for this GPU at its actual power limit.

    uv run python -m tools.mb_roofline [--force]

Spec-sheet peaks are meaningless on a 30-50 W laptop part, so the compute
ceilings (GEMM TFLOPS per precision) and the memory ceiling (DRAM GB/s) are
measured as *sustained* rates after a heat soak, with telemetry attached.

Outputs: results/raw/<machine>/machine_roofline.csv, results/machine/<machine>/ceilings.json
"""

from __future__ import annotations

import argparse
import time

import torch

from hpc.machine import machine_dir, raw_dir
from hpc.env import fingerprint, preflight
from hpc.results import append_rows, update_json
from hpc.telemetry import Telemetry

MODES = {
    # name: (dtype, fp32_precision used for float32 matmuls)
    "fp32_ieee": (torch.float32, "ieee"),
    "tf32": (torch.float32, "tf32"),
    "bf16": (torch.bfloat16, "ieee"),
    "fp16": (torch.float16, "ieee"),
}


def timed(fn, seconds: float, inner: int = 10) -> tuple[float, int]:
    """Run fn repeatedly for ~seconds; return (elapsed_s, iterations) from CUDA events.

    ``inner`` calls are queued between host syncs; size it to ~20 ms of GPU work
    so the sync gaps do not depress the measured rate of small kernels.
    """
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    torch.cuda.synchronize()
    iters, t_end = 0, time.perf_counter() + seconds
    start.record()
    while time.perf_counter() < t_end:
        for _ in range(inner):
            fn()
        iters += inner
        torch.cuda.synchronize()  # bound the queue so the wall-clock deadline is honoured
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1e3, iters


def heat_soak(seconds: float) -> None:
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    timed(lambda: a @ a, seconds)


def gemm_rows(sizes: list[int], seconds: float) -> list[dict]:
    rows = []
    for mode, (dtype, prec) in MODES.items():
        torch.backends.cuda.matmul.fp32_precision = prec
        for n in sizes:
            a = torch.randn(n, n, device="cuda", dtype=dtype)
            b = torch.randn(n, n, device="cuda", dtype=dtype)
            inner = max(10, int(20e-3 * 30e12 / (2 * n**3)))
            with Telemetry() as tel:
                elapsed, iters = timed(lambda: a @ b, seconds, inner)
            tflops = 2 * n**3 * iters / elapsed / 1e12
            rows.append({"kind": "gemm", "mode": mode, "n": n, "tflops": tflops, **tel.summary()})
            print(f"gemm {mode:9s} n={n:5d}  {tflops:6.2f} TFLOPS  "
                  f"sm {rows[-1]['sm_clock_median']} MHz  {rows[-1]['power_mean_w']:.0f} W", flush=True)
            del a, b
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    return rows


def bandwidth_rows(sizes_mb: list[int], seconds: float) -> list[dict]:
    rows = []
    for mb in sizes_mb:
        n = mb * 2**20 // 4
        x = torch.randn(n, device="cuda")
        y = torch.empty_like(x)
        z = torch.randn(n, device="cuda")
        kernels = {
            "copy": (lambda: y.copy_(x), 2),                       # read x, write y
            "triad": (lambda: torch.add(x, z, alpha=2.0, out=y), 3),  # read x, z, write y
        }
        for name, (fn, touches) in kernels.items():
            with Telemetry() as tel:
                elapsed, iters = timed(fn, seconds)
            gbps = touches * n * 4 * iters / elapsed / 1e9
            rows.append({"kind": "dram", "mode": name, "n": mb, "gbps": gbps, **tel.summary()})
            print(f"dram {name:6s} {mb:5d} MB  {gbps:7.1f} GB/s", flush=True)
        del x, y, z
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="run even if pre-flight fails (dev only)")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--soak", type=float, default=30.0, help="heat-soak seconds before measuring")
    args = ap.parse_args()

    pre = preflight(strict=not args.force)
    fp = fingerprint()
    heat_soak(args.soak)
    rows = gemm_rows([1024, 2048, 4096, 6144, 8192], args.seconds)
    rows += bandwidth_rows([64, 256, 1024], args.seconds)
    for r in rows:
        r.update({"git_sha": fp["git_sha"], "power_limit_ref_ok": not pre["preflight_failures"],
                  "preflight_failures": pre["preflight_failures"]})
    append_rows(raw_dir() / "machine_roofline.csv", rows)

    peaks = {m: max(r["tflops"] for r in rows if r.get("mode") == m and r["kind"] == "gemm") for m in MODES}
    bw = max(r["gbps"] for r in rows if r["kind"] == "dram")
    ceilings = {"measured": fp["timestamp"], "preflight_failures": pre["preflight_failures"],
                "peak_tflops": peaks, "peak_dram_gbps": bw,
                "ridge_flop_per_byte": {m: p * 1e12 / (bw * 1e9) for m, p in peaks.items()}}
    update_json(machine_dir() / "ceilings.json", {"roofline": ceilings})
    print({k: round(v, 2) for k, v in peaks.items()}, f"DRAM {bw:.0f} GB/s")


if __name__ == "__main__":
    main()
