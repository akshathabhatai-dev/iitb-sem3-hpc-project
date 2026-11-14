"""Thermal characterisation: how long until this laptop GPU reaches steady state?

    uv run python -m tools.mb_thermal --config configs/resnet50/step1/s0_replay_gpu.toml --minutes 10

Trains on one real batch replayed from GPU memory (no loader, so only the GPU heats)
from a cool start, logging telemetry at 5 Hz and throughput in 5 s bins. The
time-to-plateau and the boost -> sustained clock drop set the warmup/cooldown
constants of the benchmark protocol and give the report its thermal figure.

Outputs: results/raw/<machine>/machine_thermal.csv (bins), results/raw/<machine>/runs/thermal-*/telemetry.csv,
         results/machine/<machine>/ceilings.json ("thermal")
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime

import torch

from hpc.machine import machine_dir, raw_dir
from hpc.bench import cooldown
from hpc.config import load
from hpc.env import preflight
from hpc.results import append_rows, update_json
from hpc.telemetry import Telemetry
from hpc.train import Trainer, next_batch, plateaued
from hpc.data import make_source


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/resnet50/step1/s0_replay_gpu.toml")
    ap.add_argument("--precision", default=None, help="override compute.precision (e.g. bf16)")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--start-temp", type=float, default=50, help="cool down to this before starting")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    cfg["compute"]["sync_every_step"] = False
    if args.precision:
        cfg["compute"]["precision"] = args.precision
    pre = preflight(strict=not args.force)
    waited = cooldown(args.start_temp, 600)
    tr = Trainer(cfg)
    it, to_device = make_source(cfg, "train")
    bs = cfg["run"]["batch_size"]
    run_id = f"thermal-{cfg['meta']['name']}-{cfg['compute']['precision']}-{datetime.now():%Y%m%d-%H%M%S}"

    bins, plateau_t = [], None
    with Telemetry(interval_s=0.2) as tel:
        t0 = time.perf_counter()
        bin_t0, bin_steps = t0, 0
        while time.perf_counter() - t0 < args.minutes * 60:
            batch, _ = next_batch(it, to_device, None)
            tr.step(batch)
            bin_steps += 1
            if bin_steps % 5 == 0 and time.perf_counter() - bin_t0 >= 5:
                torch.cuda.synchronize()
                now = time.perf_counter()
                recent = [s for s in tel.samples if s["t"] >= bin_t0 - t0]
                bins.append({"run_id": run_id, "t_s": now - t0, "samples_per_s": bin_steps * bs / (now - bin_t0),
                             "sm_clock": sorted(s["sm_clock"] for s in recent)[len(recent) // 2] if recent else None,
                             "temp": recent[-1]["temp"] if recent else None,
                             "power_w": sum(s["power_w"] for s in recent) / len(recent) if recent else None,
                             "throttle_reasons": hex(recent[-1]["reasons"]) if recent else None})
                if plateau_t is None and now - t0 >= 60 and plateaued(tel, 30):
                    plateau_t = now - t0
                print(f"t={bins[-1]['t_s']:6.0f}s  {bins[-1]['samples_per_s']:7.1f}/s  "
                      f"SM {bins[-1]['sm_clock']} MHz  {bins[-1]['temp']} C  {bins[-1]['power_w']:.1f} W  "
                      f"{bins[-1]['throttle_reasons']}", flush=True)
                bin_t0, bin_steps = now, 0
    tel.to_csv(raw_dir() / "runs" / run_id / "telemetry.csv")
    append_rows(raw_dir() / "machine_thermal.csv", bins)

    first = [b for b in bins if b["t_s"] <= 30]
    last = [b for b in bins if b["t_s"] >= bins[-1]["t_s"] - 120]
    mean = lambda rows, k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    summary = {"run_id": run_id, "precision": cfg["compute"]["precision"], "cooled_s": waited,
               "preflight_failures": pre["preflight_failures"],
               "time_to_plateau_s": plateau_t,
               "first30s_samples_per_s": mean(first, "samples_per_s"), "last2min_samples_per_s": mean(last, "samples_per_s"),
               "first30s_sm_clock": mean(first, "sm_clock"), "last2min_sm_clock": mean(last, "sm_clock"),
               "last2min_temp": mean(last, "temp"), "last2min_power_w": mean(last, "power_w")}
    summary["sustained_vs_burst"] = summary["last2min_samples_per_s"] / summary["first30s_samples_per_s"]
    update_json(machine_dir() / "ceilings.json", {f"thermal_{cfg['compute']['precision']}": summary})
    print(summary)


if __name__ == "__main__":
    main()
