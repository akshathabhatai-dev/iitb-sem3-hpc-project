"""Input-pipeline SUPPLY: how many images/s can the CPU side deliver, with no GPU work?

    uv run python -m tools.mb_loader --config configs/resnet50/stage2a_uint8_gpu.toml
    uv run python -m tools.mb_loader --config configs/resnet50/baseline.toml --workers 0 2 4 8 --seconds 20

1. Worker sweep: for each num_workers, iterate the configured DataLoader (host batches
   only), warm up (CPU turbo decays to sustained power within ~1 min), then count
   images for --seconds. Gives the supply curve (img/s vs workers) and CPU core-ms per
   image; the knee sets stage1a_workers. Overlaid on the GPU's consumption rate per compute
   config it shows when a run is input-bound (supply < demand).
2. Epoch-boundary stall: time-to-first-batch of epochs 2-3 with and without persistent
   workers. Windows *spawns* workers, so re-creating them every epoch is expensive.

Outputs: results/raw/<machine>/loader_supply.csv, results/raw/<machine>/loader_epoch_stall.csv
"""

from __future__ import annotations

import argparse
import copy
import time

import psutil

from hpc.machine import raw_dir
from hpc.config import config_hash, load
from hpc.data import vision
from hpc.env import fingerprint, preflight
from hpc.results import append_rows
from hpc.train import proc_tree_cpu


def supply(cfg: dict, warmup_s: float, seconds: float) -> dict:
    loader = vision.build_loader(cfg, "train")
    it = vision.forever(loader)
    t_end = time.perf_counter() + warmup_s
    while time.perf_counter() < t_end:
        next(it)
    cpu0, n, t0 = proc_tree_cpu(), 0, time.perf_counter()
    psutil.cpu_percent(interval=None)
    while time.perf_counter() - t0 < seconds:
        n += next(it)["labels"].shape[0]
    dt = time.perf_counter() - t0
    cpu_pct = psutil.cpu_percent(interval=None)
    cpu_s = sum(v - cpu0.get(pid, 0.0) for pid, v in proc_tree_cpu().items())
    del it, loader
    return {"images_per_s": n / dt, "cpu_core_ms_per_image": 1e3 * cpu_s / n, "system_cpu_pct": cpu_pct,
            "window_s": dt}


def epoch_stall(cfg: dict, workers: int, persistent: bool, batches_per_epoch: int = 20) -> list[float]:
    """Seconds to the first batch of each of 3 short epochs (per-file source, a fixed subset)."""
    c = copy.deepcopy(cfg)
    c["data"].update(source="files", num_workers=workers, persistent_workers=persistent)
    items = vision.read_split(vision.data_root(c), "train")[: batches_per_epoch * c["run"]["batch_size"]]
    loader = vision.build_loader(c, "train", items)
    firsts = []
    for _ in range(3):
        t0 = time.perf_counter()
        for i, _batch in enumerate(loader):
            if i == 0:
                firsts.append(time.perf_counter() - t0)
    return firsts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 1, 2, 4, 6, 8, 10, 12, 16, 20])
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup-s", type=float, default=20)
    ap.add_argument("--stall-workers", type=int, default=8)
    ap.add_argument("--skip-stall", action="store_true")
    ap.add_argument("--force", action="store_true", help="skip the pre-flight gate (dev only; not valid data)")
    args = ap.parse_args()

    pre = preflight(strict=not args.force)
    fp = fingerprint()
    base = load(args.config)
    meta = {"config": base["meta"]["name"], "config_file": base["meta"]["file"], "git_sha": fp["git_sha"],
            "preflight_failures": pre["preflight_failures"], "timestamp": fp["timestamp"]}

    rows = []
    for w in args.workers:
        cfg = copy.deepcopy(base)
        cfg["data"]["num_workers"] = w
        cfg["data"]["persistent_workers"] = w > 0
        r = {**meta, "config_hash": config_hash(cfg), "num_workers": w, **supply(cfg, args.warmup_s, args.seconds)}
        rows.append(r)
        print(f"workers={w:2d}  {r['images_per_s']:7.1f} img/s  {r['cpu_core_ms_per_image']:6.1f} CPU-ms/img  "
              f"system CPU {r['system_cpu_pct']:.0f}%", flush=True)
    append_rows(raw_dir() / "loader_supply.csv", rows)

    if not args.skip_stall:
        stall = []
        for persistent in (False, True):
            firsts = epoch_stall(base, args.stall_workers, persistent)
            stall.append({**meta, "num_workers": args.stall_workers, "persistent_workers": persistent,
                          **{f"epoch{i + 1}_first_batch_s": t for i, t in enumerate(firsts)}})
            print(f"persistent={persistent!s:5s}  first batch per epoch: "
                  + "  ".join(f"{t:.2f}s" for t in firsts), flush=True)
        append_rows(raw_dir() / "loader_epoch_stall.csv", stall)


if __name__ == "__main__":
    main()
