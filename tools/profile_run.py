"""Profiling target shared by nsys, ncu and torch.profiler.

Normally launched by tools/profile.py, which picks the output folder:
    nsys/ncu: python -m tools.profile_run --config <cfg> --steps 20
    torch:    python -m tools.profile_run --config <cfg> --torch-profiler --out <dir>

Warms up (compile, cuDNN autotune, worker spawn, clocks) for --warmup-s, then
runs --steps steady-state steps inside cudaProfilerStart/Stop (nsys
--capture-range=cudaProfilerApi) and an NVTX range "profiled" (ncu
--nvtx-include "profiled/"). Each step carries NVTX ranges load/h2d/fwd/bwd/opt.

With --torch-profiler: torch.profiler instead, writing a Chrome/Perfetto trace
(<out>/raw/, git-ignored), kernel/op tables, and HTA temporal + idle-time breakdowns to <out>/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from hpc import RESULTS
from hpc.config import load
from hpc.data import make_source
from hpc.train import Trainer, next_batch
from hpc.timing import nvtx


def run_torch_profiler(tr, it, to_device, out, steps: int) -> None:
    from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(wait=2, warmup=3, active=steps, repeat=1),
                 on_trace_ready=tensorboard_trace_handler(str(raw)),
                 record_shapes=True, profile_memory=True) as prof:
        for _ in range(2 + 3 + steps):
            batch, _ = next_batch(it, to_device, None)
            tr.step(batch)
            prof.step()
    ka = prof.key_averages()
    (out / "top_cuda_kernels.txt").write_text(ka.table(sort_by="cuda_time_total", row_limit=25))
    (out / "top_cpu_ops.txt").write_text(ka.table(sort_by="cpu_time_total", row_limit=25))
    try:
        from hta.trace_analysis import TraceAnalysis
        ta = TraceAnalysis(trace_dir=str(raw))
        ta.get_temporal_breakdown(visualize=False).to_csv(out / "hta_temporal_breakdown.csv", index=False)
        idle = ta.get_idle_time_breakdown(visualize=False)
        (idle[0] if isinstance(idle, tuple) else idle).to_csv(out / "hta_idle_breakdown.csv", index=False)
        ta.get_gpu_kernel_breakdown(visualize=False)[0].to_csv(out / "hta_kernel_type_breakdown.csv", index=False)
    except Exception as e:  # HTA is an analysis convenience; keep the raw trace regardless
        (out / "hta_error.txt").write_text(f"{type(e).__name__}: {e}")
        print(f"HTA failed: {e}")
    print(f"torch.profiler outputs in {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup-s", type=float, default=60)
    ap.add_argument("--torch-profiler", action="store_true")
    ap.add_argument("--out", default=str(RESULTS / "profiles" / "adhoc"), help="torch-profiler output folder")
    args = ap.parse_args()

    cfg = load(args.config)
    tr = Trainer(cfg)
    it, to_device = make_source(cfg, "train")
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < args.warmup_s:
        batch, _ = next_batch(it, to_device, None)
        tr.step(batch)
    torch.cuda.synchronize()

    if args.torch_profiler:
        run_torch_profiler(tr, it, to_device, Path(args.out), args.steps)
        return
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
