"""PCIe host<->device transfer cost: pinned vs pageable, alpha + beta*n fit.

    uv run python -m tools.mb_pcie [--force]

Applies the Lec 14 message-cost model t(n) = alpha + n / B to the PCIe link
(Gen4 x8 here, 15.75 GB/s theoretical per direction). In a single-GPU training
job this link is the "communication" path every input batch crosses.

Outputs: results/raw/<machine>/machine_pcie.csv, results/machine/<machine>/ceilings.json ("pcie")
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from hpc.machine import machine_dir, raw_dir
from hpc.env import fingerprint, preflight
from hpc.results import append_rows, update_json

SIZES = [2**k for k in range(12, 29, 2)]  # 4 KiB .. 256 MiB


def time_copy(src: torch.Tensor, dst: torch.Tensor, reps: int) -> list[float]:
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        dst.copy_(src, non_blocking=True)
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) / 1e3)
    return times


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="run even if pre-flight fails (dev only)")
    args = ap.parse_args()
    pre = preflight(strict=not args.force)
    fp = fingerprint()

    rows = []
    for nbytes in SIZES:
        reps = 50 if nbytes < 2**22 else 15
        dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        for pinned in (True, False):
            host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pinned)
            host.fill_(1)
            for direction, (src, dst) in {"h2d": (host, dev), "d2h": (dev, host)}.items():
                time_copy(src, dst, 3)  # warmup
                t = np.array(time_copy(src, dst, reps))
                med = float(np.median(t))
                rows.append({"direction": direction, "pinned": pinned, "bytes": nbytes,
                             "t_median_s": med, "t_p5_s": float(np.percentile(t, 5)),
                             "t_p95_s": float(np.percentile(t, 95)), "gbps": nbytes / med / 1e9,
                             "git_sha": fp["git_sha"], "preflight_failures": pre["preflight_failures"]})
        print(f"{nbytes:>11,d} B  " + "  ".join(
            f"{r['direction']}{'-pin' if r['pinned'] else '-page'} {r['gbps']:6.2f} GB/s"
            for r in rows[-4:]), flush=True)
    append_rows(raw_dir() / "machine_pcie.csv", rows)

    fits = {}
    for direction in ("h2d", "d2h"):
        for pinned in (True, False):
            sel = [r for r in rows if r["direction"] == direction and r["pinned"] == pinned]
            n = np.array([r["bytes"] for r in sel], dtype=float)
            t = np.array([r["t_median_s"] for r in sel])
            # least squares on t = alpha + n * beta, weighted so small and large sizes both count
            w = 1 / t
            A = np.stack([np.ones_like(n), n], axis=1) * w[:, None]
            alpha, beta = np.linalg.lstsq(A, t * w, rcond=None)[0]
            key = f"{direction}_{'pinned' if pinned else 'pageable'}"
            fits[key] = {"alpha_us": alpha * 1e6, "bandwidth_gbps": 1 / beta / 1e9,
                         "peak_measured_gbps": max(r["gbps"] for r in sel)}
            print(f"{key:15s} alpha = {alpha * 1e6:6.1f} us   B = {1 / beta / 1e9:5.2f} GB/s")
    update_json(machine_dir() / "ceilings.json",
                {"pcie": {"measured": fp["timestamp"], "theoretical_gbps": 15.75,
                          "preflight_failures": pre["preflight_failures"], **fits}})


if __name__ == "__main__":
    main()
