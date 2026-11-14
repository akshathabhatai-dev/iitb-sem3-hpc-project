"""Largest batch (multiple of 8) that trains without OOM, per precision.

    uv run python -m tools.max_batch --config configs/resnet50/baseline.toml --precision fp32_ieee

Uses a GPU-resident synthetic batch so only model memory matters. Requires the
NVIDIA "CUDA - Sysmem Fallback Policy" = Prefer No Sysmem Fallback; otherwise
Windows may silently spill into system RAM instead of raising OOM. As a guard,
a batch whose reserved memory exceeds physical VRAM, or whose per-sample time
jumps > 2x over the previous size, is flagged as suspected fallback.

Outputs: results/raw/<machine>/max_batch.csv
"""

from __future__ import annotations

import argparse
import copy
import gc
import time

import torch

from hpc.machine import raw_dir
from hpc.config import load
from hpc.data import make_source
from hpc.env import fingerprint
from hpc.results import append_rows
from hpc.train import Trainer, next_batch


def try_batch(cfg: dict, bs: int) -> dict:
    c = copy.deepcopy(cfg)
    c["run"]["batch_size"] = bs
    c["data"]["source"] = "synthetic_gpu"
    c["compute"]["sync_every_step"] = False
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tr = it = None
    try:
        tr = Trainer(c)
        it, to_device = make_source(c, "train")
        for _ in range(3):
            tr.step(next_batch(it, to_device, None)[0])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            tr.step(next_batch(it, to_device, None)[0])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 5 * 1e3
        return {"batch_size": bs, "ok": True, "step_ms": ms, "ms_per_sample": ms / bs,
                "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
    except torch.OutOfMemoryError:
        return {"batch_size": bs, "ok": False}
    finally:
        del tr, it
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--precision", default=None)
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--max", type=int, default=512)
    args = ap.parse_args()
    cfg = load(args.config)
    if args.precision:
        cfg["compute"]["precision"] = args.precision
    if args.channels_last:
        cfg["compute"]["channels_last"] = True
    total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
    fp = fingerprint()

    results, prev = [], None

    def probe(bs):
        nonlocal prev
        r = try_batch(cfg, bs)
        if r["ok"]:
            r["suspect_sysmem_fallback"] = bool(
                r["peak_reserved_mib"] > total_mib
                or (prev is not None and r["ms_per_sample"] > 2 * prev["ms_per_sample"]))
            prev = r
        results.append(r)
        print(f"bs={bs:4d} {'ok ' if r['ok'] else 'OOM'} " + (
            f"{r['step_ms']:.0f} ms/step  reserved {r['peak_reserved_mib']:.0f}/{total_mib:.0f} MiB"
            f"{'  SUSPECT SYSMEM FALLBACK' if r['suspect_sysmem_fallback'] else ''}" if r["ok"] else ""), flush=True)
        return r["ok"] and not r["suspect_sysmem_fallback"]

    lo, bs = 0, 8
    while bs <= args.max and probe(bs):  # doubling phase
        lo, bs = bs, bs * 2
    hi = bs
    while hi - lo > 8:  # bisect on multiples of 8
        mid = (lo + hi) // 16 * 8
        if probe(mid):
            lo = mid
        else:
            hi = mid
    print(f"max batch ({cfg['run']['model']}, {cfg['compute']['precision']}"
          f"{', channels_last' if args.channels_last else ''}): {lo}")
    append_rows(raw_dir() / "max_batch.csv", [
        {**r, "model": cfg["run"]["model"], "precision": cfg["compute"]["precision"],
         "channels_last": bool(cfg["compute"].get("channels_last")), "max_ok_batch": lo,
         "vram_total_mib": total_mib, "git_sha": fp["git_sha"]} for r in results])


if __name__ == "__main__":
    main()
