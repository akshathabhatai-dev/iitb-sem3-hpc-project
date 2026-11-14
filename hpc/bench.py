"""Suite runner: interleaved repeats, cooldown gate, resumable.

    uv run python -m hpc.bench --suite stages
    uv run python -m hpc.bench --suite stages --dry-run
    uv run python -m hpc.bench --suite stages --only resnet50/stage1a_workers     # one stage at a time

A suite file (configs/suites/<name>.toml) lists configs and a repeat count. --only keeps the
configs whose path contains any of the given substrings, so a suite can be measured stage by
stage without editing it.
Configs are interleaved round-robin (A B C A B C ...) so slow thermal drift is
spread evenly across configs. Each run is a fresh process (no allocator or
compile-cache state carried between configs). (config hash, repeat) pairs already in
results/raw/<machine>/<suite>.csv are skipped, so an interrupted overnight run resumes. The file is this
machine's (hpc.machine): runs measured on another machine never count as done here.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import tomllib

import pandas as pd

from hpc import ROOT
from hpc.machine import machine_id, raw_dir
from hpc.config import config_hash, load
from hpc.telemetry import nvml_handle, read_gpu


def cooldown(max_temp: float, max_s: float) -> float:
    """Wait until the GPU is at or below max_temp (bounded by max_s). Returns seconds waited."""
    h = nvml_handle()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < max_s and read_gpu(h)["temp"] > max_temp:
        time.sleep(2)
    return time.perf_counter() - t0


def done_pairs(suite: str) -> set[tuple[str, int]]:
    """(config hash, repeat) pairs already measured on this machine. Keyed by settings, not file name, so
    renaming or moving a config keeps its rows, while editing an unmeasured config's keys re-runs it."""
    path = raw_dir() / f"{suite}.csv"
    if not path.exists():
        return set()
    df = pd.read_csv(path, usecols=["config_hash", "repeat"])
    return set(zip(df["config_hash"], df["repeat"].astype(int)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, help="configs/suites/<suite>.toml")
    ap.add_argument("--repeats", type=int, default=None, help="override the suite's repeat count")
    ap.add_argument("--only", nargs="+", default=None, metavar="SUBSTR",
                    help="only the configs whose path contains one of these, e.g. resnet50/stage1a_workers")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="pass --force to runs (dev only)")
    args = ap.parse_args()

    with open(ROOT / "configs" / "suites" / f"{args.suite}.toml", "rb") as f:
        suite = tomllib.load(f)
    repeats = args.repeats or suite.get("repeats", 3)
    configs = suite["configs"]
    if args.only:
        configs = [c for c in configs if any(s in c for s in args.only)]
        if not configs:
            sys.exit(f"--only {' '.join(args.only)} matches no config of suite {args.suite}")
        print("--only keeps: " + ", ".join(configs))
    hashes = {c: config_hash(load(c)) for c in configs}
    done = done_pairs(args.suite)
    plan = [(r, c) for r in range(repeats) for c in configs if (hashes[c], r) not in done]
    print(f"machine {machine_id()}: results in {raw_dir().relative_to(ROOT).as_posix()}/")
    print(f"suite {args.suite}: {len(configs)} configs x {repeats} repeats, "
          f"{len(plan)} runs to go ({len(configs) * repeats - len(plan)} already done)")
    if args.dry_run or not plan:
        for r, c in plan:
            print(f"  r{r}  {c}")
        return

    if suite.get("warm_cache"):
        from tools.warm_cache import warm
        warm()
    failures = []
    for i, (r, c) in enumerate(plan, 1):
        waited = cooldown(suite.get("cooldown_temp_c", 60), suite.get("cooldown_max_s", 60))
        print(f"[{i}/{len(plan)}] r{r} {c}  (cooled {waited:.0f}s)", flush=True)
        cmd = [sys.executable, "-m", "hpc.train", "--config", c, "--mode", "bench",
               "--suite", args.suite, "--repeat", str(r), *suite.get("extra_args", [])]
        if args.force:
            cmd.append("--force")
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failures.append((r, c))
            print(f"  FAILED r{r} {c}", flush=True)
    if failures:
        print(f"{len(failures)} failed runs:", *failures, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
