"""Background GPU/CPU telemetry sampler.

A daemon thread samples NVML (clocks, temperature, power, enforced power limit,
utilisation, memory, clock-event reasons) and psutil (CPU %, disk reads) at a
fixed rate. Benchmarks attach a summary of the timed window to every result row
so throttled or thermally drifting runs are visible rather than silent.
"""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

import psutil
import pynvml

# NVML clock-event ("throttle") reason bits.
REASON_GPU_IDLE = 0x1
REASON_SW_POWER_CAP = 0x4
REASON_HW_SLOWDOWN = 0x8
REASON_SW_THERMAL = 0x20
REASON_HW_THERMAL = 0x40
REASON_HW_POWER_BRAKE = 0x80
_THROTTLE_MASK = (REASON_SW_POWER_CAP | REASON_HW_SLOWDOWN | REASON_SW_THERMAL
                  | REASON_HW_THERMAL | REASON_HW_POWER_BRAKE)

_nvml_ready = False


def nvml_handle(index: int = 0):
    global _nvml_ready
    if not _nvml_ready:
        pynvml.nvmlInit()
        _nvml_ready = True
    return pynvml.nvmlDeviceGetHandleByIndex(index)


def _clock_event_reasons(h) -> int:
    fn = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) \
        or pynvml.nvmlDeviceGetCurrentClocksThrottleReasons
    return int(fn(h))


def read_gpu(h) -> dict:
    """One NVML sample. Power is in watts, clocks in MHz, memory in MiB.

    This laptop's power sensor reports ~588 W when the GPU idles (verified against a
    45 W limit); samples above 2x the enforced limit are stored as NaN, not averaged.
    """
    nan = float("nan")

    def q(fn, *args):
        # NVML intermittently returns "Unknown Error" while the idle dGPU is power-gated
        # (Optimus); one bad query must not kill the sampler thread.
        try:
            return fn(h, *args)
        except pynvml.NVMLError:
            return None

    util = q(pynvml.nvmlDeviceGetUtilizationRates)
    limit_mw = q(pynvml.nvmlDeviceGetEnforcedPowerLimit)
    power_mw = q(pynvml.nvmlDeviceGetPowerUsage)
    mem = q(pynvml.nvmlDeviceGetMemoryInfo)
    reasons = q(_clock_event_reasons)
    limit = limit_mw / 1000.0 if limit_mw is not None else nan
    power = power_mw / 1000.0 if power_mw is not None else nan
    return {
        "sm_clock": q(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_SM) or nan,
        "mem_clock": q(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_MEM) or nan,
        "temp": q(pynvml.nvmlDeviceGetTemperature, pynvml.NVML_TEMPERATURE_GPU) or nan,
        "power_w": power if power <= 2 * limit else nan,
        "power_limit_w": limit,
        "gpu_util": util.gpu if util else nan,
        "mem_util": util.memory if util else nan,
        "mem_used_mib": mem.used / 2**20 if mem else nan,
        "reasons": reasons if reasons is not None else 0,
    }


class Telemetry:
    """Samples in a daemon thread; use as a context manager around a run."""

    def __init__(self, interval_s: float = 0.2, device_index: int = 0):
        self.interval_s = interval_s
        self.handle = nvml_handle(device_index)
        self.samples: list[dict] = []
        self.marks: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="telemetry", daemon=True)

    def __enter__(self) -> "Telemetry":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        psutil.cpu_percent(interval=None)  # prime the CPU counter
        self._t0 = time.perf_counter()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def mark(self, label: str) -> float:
        t = time.perf_counter() - self._t0
        self.marks[label] = t
        return t

    def _loop(self) -> None:
        last_disk = psutil.disk_io_counters()
        last_t = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            disk = psutil.disk_io_counters()
            dt = max(now - last_t, 1e-6)
            row = {"t": now - self._t0, **read_gpu(self.handle),
                   "cpu_pct": psutil.cpu_percent(interval=None),
                   "disk_read_mbps": (disk.read_bytes - last_disk.read_bytes) / dt / 1e6}
            self.samples.append(row)
            last_disk, last_t = disk, now
            self._stop.wait(self.interval_s)

    def window(self, start: str | None = None, end: str | None = None) -> list[dict]:
        t0 = self.marks.get(start, float("-inf")) if start else float("-inf")
        t1 = self.marks.get(end, float("inf")) if end else float("inf")
        return [s for s in self.samples if t0 <= s["t"] <= t1]

    def summary(self, start: str | None = None, end: str | None = None) -> dict:
        rows = self.window(start, end)
        if not rows:
            return {}

        def col(k):
            vals = sorted(r[k] for r in rows if r[k] == r[k])  # drop NaN (failed NVML queries)
            return vals or [float("nan")]

        def median(v):
            return v[len(v) // 2]

        def mean(k):
            v = col(k)
            return sum(v) / len(v)

        def frac(mask):
            return sum(1 for r in rows if r["reasons"] & mask) / len(rows)

        sm = col("sm_clock")
        valid_power = sum(1 for r in rows if r["power_w"] == r["power_w"])
        return {
            "tel_samples": len(rows),
            "sm_clock_median": median(sm),
            "sm_clock_mean": mean("sm_clock"),
            "sm_clock_p5": sm[int(0.05 * (len(sm) - 1))],
            "mem_clock_median": median(col("mem_clock")),
            "temp_mean": mean("temp"),
            "temp_max": max(col("temp")),
            "power_mean_w": mean("power_w"),
            "power_max_w": max(col("power_w")),
            "power_invalid_frac": 1 - valid_power / len(rows),
            "power_limit_mean_w": mean("power_limit_w"),
            "power_limit_min_w": min(col("power_limit_w")),
            "power_limit_max_w": max(col("power_limit_w")),
            "gpu_util_mean": mean("gpu_util"),
            "mem_used_max_mib": max(col("mem_used_mib")),
            "cpu_pct_mean": mean("cpu_pct"),
            "disk_read_mbps_mean": mean("disk_read_mbps"),
            "throttled_frac": frac(_THROTTLE_MASK),
            "power_capped_frac": frac(REASON_SW_POWER_CAP),
            "thermal_frac": frac(REASON_SW_THERMAL | REASON_HW_THERMAL),
        }

    def to_csv(self, path: Path) -> None:
        if not self.samples:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.samples[0].keys()))
            w.writeheader()
            w.writerows(self.samples)
