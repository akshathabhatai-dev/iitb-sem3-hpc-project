"""CPU multithreading: ResNet-50 fwd+bwd on the CPU vs intra-op thread count.

    uv run python -m tools.mb_cpu_threads [--threads 1 2 4 6 8 12 16 22]

Covers the "CPU multithreading" wording of the Project 1 objective with a
strong-scaling curve on the hybrid Core Ultra 9 185H (6 P + 8 E + 2 LP-E cores),
fits Amdahl's law S(p) = 1 / ((1 - f) + f / p), and gives the CPU-vs-GPU context
for the GPU ladder. Thread counts run ascending then descending so turbo/thermal
drift shows up as a gap between the two passes rather than as bias.

Outputs: results/raw/<machine>/cpu_threads.csv, results/machine/<machine>/ceilings.json ("cpu_threads")
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import timm
import torch
from torch import nn

from hpc.machine import machine_dir, raw_dir
from hpc.env import fingerprint
from hpc.results import append_rows, update_json


def measure(model, opt, x, y, loss_fn, min_s: float, min_steps: int) -> float:
    def step():
        loss_fn(model(x), y).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    step()
    step()
    n, t0 = 0, time.perf_counter()
    while n < min_steps or time.perf_counter() - t0 < min_s:
        step()
        n += 1
    return n * x.shape[0] / (time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12, 16, 22])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--min-s", type=float, default=30)
    ap.add_argument("--min-steps", type=int, default=3)
    args = ap.parse_args()
    fp = fingerprint()

    model = timm.create_model("resnet50.a1_in1k", pretrained=False, num_classes=101)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    x = torch.randn(args.batch_size, 3, 224, 224)
    y = torch.randint(0, 101, (args.batch_size,))
    loss_fn = nn.CrossEntropyLoss()

    rows = []
    order = args.threads + args.threads[::-1]
    for i, p in enumerate(order):
        torch.set_num_threads(p)
        ips = measure(model, opt, x, y, loss_fn, args.min_s, args.min_steps)
        rows.append({"threads": p, "pass": "up" if i < len(args.threads) else "down",
                     "images_per_s": ips, "git_sha": fp["git_sha"], "cpu": fp["cpu"]})
        print(f"{rows[-1]['pass']:4s} threads={p:2d}  {ips:6.2f} img/s", flush=True)

    best = {p: max(r["images_per_s"] for r in rows if r["threads"] == p) for p in args.threads}
    t1 = best[1]
    ps = np.array(sorted(best))
    speedup = np.array([best[p] / t1 for p in ps])
    # Amdahl: 1/S = (1 - f) + f/p is linear in 1/p -> least squares for f
    A = np.stack([np.ones_like(ps, dtype=float), 1 / ps], axis=1)
    c, slope = np.linalg.lstsq(A, 1 / speedup, rcond=None)[0]
    f = float(slope)
    for r in rows:
        r["speedup"] = r["images_per_s"] / t1
        r["efficiency"] = r["speedup"] / r["threads"]
    append_rows(raw_dir() / "cpu_threads.csv", rows)
    update_json(machine_dir() / "ceilings.json", {"cpu_threads": {
        "measured": fp["timestamp"], "best_images_per_s": best, "amdahl_parallel_fraction": f,
        "amdahl_intercept": float(c), "max_speedup_bound": 1 / (1 - f) if f < 1 else None}})
    print(f"Amdahl parallel fraction f = {f:.3f}  (speedup bound {1 / (1 - f):.1f}x)")


if __name__ == "__main__":
    main()
