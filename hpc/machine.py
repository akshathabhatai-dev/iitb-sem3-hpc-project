"""Which machine is running, and where its results live.

    uv run python -m hpc.machine              # this machine's id, e.g. rtx4060-laptop_ultra9-185h
    uv run python -m hpc.machine --describe   # id plus GPU, CPU, OS, RAM

Timings, ceilings, the pre-flight reference and profiles belong to one machine, so each machine keeps them in
its own folder: results/raw/<id>/, results/machine/<id>/, results/summary/<id>/, results/profiles/<id>/.
A second laptop therefore runs every stage itself (nothing is skipped because another machine measured it) and
its tables compare only its own runs. The id is a slug of the GPU and CPU model (no hostname goes into git);
set HPC_MACHINE to override it, e.g. to tell two identical laptops apart.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
from functools import lru_cache
from pathlib import Path

from hpc import RESULTS


def cpu_name() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        pass
    try:  # Linux
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def gpu_name() -> str | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
        return name.decode() if isinstance(name, bytes) else name
    except Exception:
        return None


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def gpu_slug(name: str | None) -> str:
    """NVIDIA GeForce RTX 4060 Laptop GPU -> rtx4060-laptop; NVIDIA RTX 3000 Ada Generation Laptop GPU ->
    rtx3000-ada-laptop."""
    if not name:
        return "cpu-only"
    s = re.sub(r"\b(NVIDIA|GeForce|Generation|GPU)\b", " ", name, flags=re.I)
    s = re.sub(r"\b(RTX|GTX|RX|MX)\s+(\d)", r"\1\2", s, flags=re.I)
    return _slug(s)


def cpu_slug(name: str) -> str:
    """Intel(R) Core(TM) Ultra 9 185H -> ultra9-185h; 13th Gen Intel(R) Core(TM) i7-13620H -> i7-13620h;
    AMD Ryzen 7 7840HS w/ Radeon 780M Graphics -> ryzen7-7840hs."""
    s = re.split(r"\s+(?:w/|with)\s+|\s+@\s+", name, maxsplit=1)[0]
    s = re.sub(r"\(R\)|\(TM\)|\b\d+(st|nd|rd|th) Gen\b|\b(Intel|AMD|Core|Processor|CPU)\b", " ", s, flags=re.I)
    s = re.sub(r"\b(Ultra|Ryzen|Threadripper)\s+(\d+)\b", r"\1\2", s, flags=re.I)
    return _slug(s) or "cpu"


@lru_cache(maxsize=None)
def machine_id() -> str:
    override = os.environ.get("HPC_MACHINE", "").strip()
    if override:  # a folder name: keep the "_" between the GPU and CPU parts
        return "_".join(_slug(part) for part in override.split("_"))
    return f"{gpu_slug(gpu_name())}_{cpu_slug(cpu_name())}"


def raw_dir(machine: str | None = None) -> Path:
    """results/raw/<machine>/: suite CSVs, runs/<run_id>/, microbenchmark CSVs."""
    return RESULTS / "raw" / (machine or machine_id())


def machine_dir(machine: str | None = None) -> Path:
    """results/machine/<machine>/: reference.json (pre-flight), ceilings.json, smoke.json."""
    return RESULTS / "machine" / (machine or machine_id())


def summary_dir(machine: str | None = None) -> Path:
    return RESULTS / "summary" / (machine or machine_id())


def profiles_dir(machine: str | None = None) -> Path:
    return RESULTS / "profiles" / (machine or machine_id())


def known_machines() -> list[str]:
    """Machines with results in this repo (folders under results/raw/)."""
    base = RESULTS / "raw"
    return sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []


def describe() -> dict:
    import psutil
    return {"machine": machine_id(), "gpu": gpu_name(), "cpu": cpu_name(), "os": platform.platform(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "override": bool(os.environ.get("HPC_MACHINE", "").strip())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true", help="also print GPU, CPU, OS and RAM")
    args = ap.parse_args()
    if args.describe:
        for k, v in describe().items():
            print(f"{k:9s} {v}")
        others = [m for m in known_machines() if m != machine_id()]
        print(f"{'others':9s} {', '.join(others) or '-'}")
    else:
        print(machine_id())


if __name__ == "__main__":
    main()
