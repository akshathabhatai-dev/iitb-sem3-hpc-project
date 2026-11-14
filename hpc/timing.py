"""Per-step timing that does not perturb asynchronous execution.

- Data-wait is host wall time spent inside ``next(loader)``.
- Phase times (h2d / fwd / bwd / opt) come from CUDA events that are only read
  back after the timed window, so no per-step ``synchronize()`` is introduced.
- Every phase is also an NVTX range, so Nsight timelines are labelled for free.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import torch


@contextmanager
def nvtx(name: str):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


class StepTimer:
    def __init__(self) -> None:
        self.steps: list[dict] = []
        self._pending: list[tuple[dict, list]] = []
        self._tick = torch.zeros(1, device="cuda")

    def begin_step(self, data_wait_s: float, extra: dict | None = None) -> None:
        self._row = {"data_wait_ms": data_wait_s * 1e3, "host_t": time.perf_counter(), **(extra or {})}
        self._events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        # A one-element kernel before the step's first event. When the stream's last operation was the previous
        # step's loss.item() copy (device-to-host), a timing event recorded now queues behind the next batch's
        # side-stream H2D copy and the step's kernels wait for it: no copy/compute overlap while timing (measured
        # on this laptop, 2026-11-14; docs/plan/2026-11-14-stream-prefetcher-wait-order.md). ~10 us per step.
        self._tick.add_(1)
        self._step_start = torch.cuda.Event(enable_timing=True)
        self._step_start.record()

    @contextmanager
    def phase(self, name: str):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.nvtx.range_push(name)
        start.record()
        try:
            yield
        finally:
            end.record()
            torch.cuda.nvtx.range_pop()
            self._events.append((name, start, end))

    def end_step(self) -> None:
        step_end = torch.cuda.Event(enable_timing=True)
        step_end.record()
        self._pending.append((self._row, [("gpu_step", self._step_start, step_end), *self._events]))

    def finalize(self) -> list[dict]:
        """Synchronise once and resolve all recorded events into per-step rows."""
        torch.cuda.synchronize()
        out = []
        prev_host = None
        for row, events in self._pending:
            r = dict(row)
            for name, s, e in events:
                r[f"{name}_ms"] = r.get(f"{name}_ms", 0.0) + s.elapsed_time(e)
            host_t = r.pop("host_t")
            r["host_step_ms"] = (host_t - prev_host) * 1e3 if prev_host is not None else float("nan")
            prev_host = host_t
            out.append(r)
        self._pending.clear()
        self.steps.extend(out)
        return out
