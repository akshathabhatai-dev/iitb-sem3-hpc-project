"""Profiling target that Nsight Systems and Nsight Compute launch (docs/GUIDE_resnet50.md, docs/GUIDE_bert.md).

Start it with the BASE interpreter through tools/venv_exec.py, never via `uv run` or the venv python.exe
(a launcher: the profiler would see the launcher, and Nsight drops the variable it relies on):
    nsys profile --capture-range=cudaProfilerApi ... <base python.exe> tools/venv_exec.py -m tools.profile_run --config <cfg> --steps 20
    ncu --profile-from-start off ...                <base python.exe> tools/venv_exec.py -m tools.profile_run --config <cfg> --steps 3

Warms up (compile, cuDNN autotune, worker spawn, clocks) for --warmup-s, then runs --steps
steady-state steps inside cudaProfilerStart/Stop, which gates both nsys (--capture-range=cudaProfilerApi)
and ncu (--profile-from-start off) for every thread of the process. An NVTX range filter would not do
for ncu: NVTX ranges are per thread and the backward kernels are launched by PyTorch's autograd thread.
The window is also an NVTX range "profiled"; each step is an NVTX range "step" holding load/h2d/fwd/bwd/opt.

Refuses to start unless the benchmark pre-flight gate passes (AC power, reference power mode): on battery
the timeline itself changes (the loader's share of a step nearly doubled in a test), so such a capture is
not evidence. --force skips the gate for development only.
"""

from __future__ import annotations

import argparse
import time

import torch

from hpc.config import load
from hpc.data import make_source
from hpc.env import preflight
from hpc.train import Trainer, next_batch
from hpc.timing import nvtx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup-s", type=float, default=60)
    ap.add_argument("--force", action="store_true", help="profile even if the pre-flight gate fails (dev only)")
    args = ap.parse_args()

    preflight(strict=not args.force)
    cfg = load(args.config)
    tr = Trainer(cfg)
    it, to_device = make_source(cfg, "train")
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < args.warmup_s:
        batch, _ = next_batch(it, to_device, None)
        tr.step(batch)
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    with nvtx("profiled"):
        for _ in range(args.steps):
            with nvtx("step"):
                batch, _ = next_batch(it, to_device, None)
                tr.step(batch)
        torch.cuda.synchronize()
    torch.cuda.profiler.stop()


if __name__ == "__main__":
    main()
