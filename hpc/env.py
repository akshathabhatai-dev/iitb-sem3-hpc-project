"""Environment fingerprint, pre-flight gate and Day-1 smoke tests.

    uv run python -m hpc.env --check            # smoke tests -> results/machine/smoke.json
    uv run python -m hpc.env --preflight        # show the gate verdict
    uv run python -m hpc.env --record-reference # store power limit/mode as the benchmark reference
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import psutil

from hpc import RESULTS, ROOT

MACHINE = RESULTS / "machine"
REFERENCE_FILE = MACHINE / "reference.json"

_OVERLAYS = {
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "best_power_efficiency",
    "00000000-0000-0000-0000-000000000000": "balanced",
    "ded574b5-45a0-4f42-8737-46345c09c238": "best_performance",
}


class PreflightError(RuntimeError):
    pass


# ---------------------------------------------------------------- host state

def on_ac_power() -> bool | None:
    class SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    s = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return None
    return {0: False, 1: True}.get(s.ACLineStatus)


def power_mode() -> str:
    """Effective Windows power-mode overlay (the Settings > Power mode slider)."""
    class GUID(ctypes.Structure):
        _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort),
                    ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]
    g = GUID()
    try:
        if ctypes.windll.powrprof.PowerGetEffectiveOverlayScheme(ctypes.byref(g)) != 0:
            return "unknown"
    except (AttributeError, OSError):
        return "unknown"
    d4 = bytes(g.Data4)
    guid = f"{g.Data1:08x}-{g.Data2:04x}-{g.Data3:04x}-{d4[:2].hex()}-{d4[2:].hex()}"
    return _OVERLAYS.get(guid, guid)


def cpu_name() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor()


def git_state() -> dict:
    def run(*args):
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    sha = run("rev-parse", "--short", "HEAD") or "no-commit"
    return {"git_sha": sha, "git_dirty": bool(run("status", "--porcelain"))}


def find_tool(name: str) -> str | None:
    """Locate nsys/ncu on PATH or in the default NVIDIA install folders."""
    found = shutil.which(name)
    if found:
        return found
    for base in (Path(r"C:\Program Files\NVIDIA Corporation"),
                 Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit")):
        if base.exists():
            hits = sorted(base.glob(f"**/{name}.exe"), reverse=True)
            if hits:
                return str(hits[0])
    return None


# ---------------------------------------------------------------- fingerprint

def fingerprint() -> dict:
    import torch
    from hpc.telemetry import nvml_handle
    import pynvml

    fp = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": cpu_name(),
        "cpu_cores": psutil.cpu_count(logical=False),
        "cpu_threads": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        **git_state(),
    }
    for mod in ("torchvision", "triton", "timm", "transformers", "datasets"):
        try:
            fp[mod] = __import__(mod).__version__
        except Exception:
            fp[mod] = None
    if torch.cuda.is_available():
        h = nvml_handle()
        fp["gpu"] = torch.cuda.get_device_name(0)
        fp["gpu_cc"] = "%d.%d" % torch.cuda.get_device_capability(0)
        fp["driver"] = pynvml.nvmlSystemGetDriverVersion()
        fp["gpu_power_max_w"] = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(h)[1] / 1000
    return fp


# ---------------------------------------------------------------- pre-flight

def preflight(strict: bool = True, require_reference: bool = True) -> dict:
    """Snapshot host/GPU state; raise PreflightError if benchmarks would be invalid."""
    from hpc.telemetry import nvml_handle, read_gpu

    gpu = read_gpu(nvml_handle())
    snap = {"ac_power": on_ac_power(), "power_mode": power_mode(), **{f"pre_{k}": v for k, v in gpu.items()}}
    failures = []
    if snap["ac_power"] is not True:
        failures.append("not on AC power")
    ref = json.loads(REFERENCE_FILE.read_text()) if REFERENCE_FILE.exists() else None
    if ref is None:
        if require_reference:
            failures.append(f"no reference recorded ({REFERENCE_FILE.relative_to(ROOT)}); run --record-reference")
    else:
        # Dynamic Boost moves the enforced limit (35-50 W on AC) with CPU load, so it is logged
        # as a telemetry covariate rather than gated; only the battery-level cap is rejected.
        if gpu["power_limit_w"] < ref["min_ac_power_limit_w"]:
            failures.append(f"GPU power limit {gpu['power_limit_w']:.1f} W below the AC range "
                            f"(>= {ref['min_ac_power_limit_w']:.0f} W) - battery/eco cap?")
        if snap["power_mode"] != ref["power_mode"]:
            failures.append(f"power mode {snap['power_mode']} != reference {ref['power_mode']}")
    snap["preflight_failures"] = "; ".join(failures)
    if strict and failures:
        raise PreflightError("Pre-flight failed: " + "; ".join(failures))
    return snap


def record_reference(sample_s: float = 20) -> dict:
    """Store the benchmark configuration: AC, power mode, and the observed idle power-limit range."""
    from hpc.telemetry import nvml_handle, read_gpu
    snap = preflight(strict=False, require_reference=False)
    if snap["ac_power"] is not True:
        raise PreflightError("Refusing to record a reference while on battery.")
    h = nvml_handle()
    limits = []
    t_end = time.perf_counter() + sample_s
    while time.perf_counter() < t_end:
        limits.append(read_gpu(h)["power_limit_w"])
        time.sleep(0.5)
    ref = {"recorded": datetime.now().isoformat(timespec="seconds"), "power_mode": snap["power_mode"],
           "idle_power_limit_range_w": [min(limits), max(limits)],
           # 30 W is the battery cap seen on this laptop; Dynamic Boost's AC floor is 35 W
           "min_ac_power_limit_w": 33.0}
    MACHINE.mkdir(parents=True, exist_ok=True)
    REFERENCE_FILE.write_text(json.dumps(ref, indent=2))
    return ref


# ---------------------------------------------------------------- smoke tests

def _smoke_cuda():
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    return f"{torch.cuda.get_device_name(0)} cc={torch.cuda.get_device_capability(0)}"


def _smoke_precision_api():
    import torch
    m, c = torch.backends.cuda.matmul, torch.backends.cudnn.conv
    for mode in ("ieee", "tf32", "ieee"):
        m.fp32_precision = mode
        c.fp32_precision = mode
        assert m.fp32_precision == mode and c.fp32_precision == mode
    return "matmul/conv fp32_precision settable (left at ieee)"


def _smoke_bf16_matmul():
    import torch
    a = torch.randn(2048, 2048, device="cuda")
    b = torch.randn(2048, 2048, device="cuda")
    ref = a.double() @ b.double()
    err = ((a.bfloat16() @ b.bfloat16()).double() - ref).abs().max() / ref.abs().max()
    assert err < 2e-2, f"bf16 rel err {err:.3g}"
    return f"bf16 max rel err {err:.2e}"


def _compile_check(model, x):
    import torch
    torch._dynamo.reset()
    eager_out = model(x)
    compiled = torch.compile(model)
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = compiled(x)
    out.float().sum().backward()
    torch.cuda.synchronize()
    first = time.perf_counter() - t0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        diff = (compiled(x).float() - model(x).float()).abs().max().item()
    assert eager_out.shape == out.shape
    return f"first fwd+bwd incl. compile {first:.1f}s, bf16 compiled-vs-eager max diff {diff:.3g}"


def _smoke_compile_cnn():
    import torch
    from torch import nn
    model = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                          nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10)).cuda().eval()
    return _compile_check(model, torch.randn(16, 3, 64, 64, device="cuda"))


def _smoke_compile_transformer():
    import torch
    from torch import nn
    model = nn.TransformerEncoderLayer(256, 4, 1024, batch_first=True).cuda().eval()
    return _compile_check(model, torch.randn(8, 128, 256, device="cuda"))


def _smoke_decode_jpeg_cuda():
    import torch
    from torchvision.io import decode_jpeg, encode_jpeg
    img = (torch.rand(3, 384, 512) * 255).to(torch.uint8)
    data = encode_jpeg(img, quality=90)
    cpu = decode_jpeg(data)
    gpu = decode_jpeg(data, device="cuda")
    diff = (gpu.cpu().int() - cpu.int()).abs().max().item()
    batch = decode_jpeg([data] * 8, device="cuda")
    return f"nvJPEG ok, max |gpu-cpu| = {diff} levels, batched x{len(batch)} ok"


def _smoke_power_under_load():
    """Load the GPU for ~6 s and check the power sensor reports something plausible."""
    import torch
    from hpc.telemetry import Telemetry
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    with Telemetry(interval_s=0.2) as tel:
        t_end = time.perf_counter() + 6
        while time.perf_counter() < t_end:
            for _ in range(20):
                a @ a
            torch.cuda.synchronize()
    s = tel.summary()
    plausible = 0 < s["power_max_w"] <= 1.5 * s["power_limit_max_w"]
    msg = (f"power max {s['power_max_w']:.1f} W (limit {s['power_limit_max_w']:.0f} W), "
           f"SM clock median {s['sm_clock_median']} MHz, temp max {s['temp_max']} C, "
           f"power-capped {s['power_capped_frac']:.0%} -> {'plausible' if plausible else 'IMPLAUSIBLE'}")
    assert plausible, msg
    return msg


def _smoke_tools():
    found = {t: find_tool(t) for t in ("nsys", "ncu")}
    missing = [t for t, p in found.items() if not p]
    assert not missing, f"not found: {', '.join(missing)} (install Nsight Systems/Compute)"
    return "; ".join(f"{t}={p}" for t, p in found.items())


SMOKE_TESTS = [
    ("cuda", _smoke_cuda),
    ("precision_api", _smoke_precision_api),
    ("bf16_matmul", _smoke_bf16_matmul),
    ("compile_cnn", _smoke_compile_cnn),
    ("compile_transformer", _smoke_compile_transformer),
    ("decode_jpeg_cuda", _smoke_decode_jpeg_cuda),
    ("power_under_load", _smoke_power_under_load),
    ("nsight_tools", _smoke_tools),
]


def run_smoke_tests() -> list[dict]:
    results = []
    for name, fn in SMOKE_TESTS:
        t0 = time.perf_counter()
        try:
            detail, ok = fn(), True
        except Exception as e:  # report every failure, keep going
            detail, ok = f"{type(e).__name__}: {e}", False
            if not isinstance(e, AssertionError):
                detail += "\n" + "".join(traceback.format_exception(e)[-3:])
        results.append({"test": name, "ok": ok, "seconds": round(time.perf_counter() - t0, 1),
                        "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name:20s} {results[-1]['seconds']:6.1f}s  {detail}", flush=True)
    MACHINE.mkdir(parents=True, exist_ok=True)
    (MACHINE / "smoke.json").write_text(json.dumps(
        {"fingerprint": fingerprint(), "preflight": preflight(strict=False, require_reference=False),
         "results": results}, indent=2, default=str))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run smoke tests")
    ap.add_argument("--preflight", action="store_true", help="print the pre-flight verdict")
    ap.add_argument("--record-reference", action="store_true",
                    help="store current power limit/mode as the benchmark reference")
    ap.add_argument("--fingerprint", action="store_true")
    args = ap.parse_args()
    if args.fingerprint:
        print(json.dumps(fingerprint(), indent=2))
    if args.preflight:
        print(json.dumps(preflight(strict=False), indent=2))
    if args.record_reference:
        print(json.dumps(record_reference(), indent=2))
    if args.check:
        results = run_smoke_tests()
        sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
