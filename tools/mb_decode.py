"""Single-core CPU cost of each input-pipeline stage, per image.

    uv run python -m tools.mb_decode [--n 400]

Times, on one core in this process: file read, JPEG decode (PIL vs
torchvision/libjpeg-turbo), and the full baseline train transform (float_cpu)
vs the uint8 variant. 1 / (ms per image) is the per-worker supply ceiling the
loader can never beat; the worker sweep in Step 2 tests how close N workers get
to N x this.

Outputs: results/raw/<machine>/machine_decode.csv
"""

from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
from PIL import Image
from torchvision.io import decode_jpeg

from hpc import DATA
from hpc.machine import raw_dir
from hpc.data.vision import make_transform, read_split
from hpc.env import fingerprint
from hpc.results import append_rows


def per_image_ms(fn, items, warm: int = 20) -> tuple[float, float]:
    for p in items[:warm]:
        fn(p)
    t = []
    for p in items[warm:]:
        t0 = time.perf_counter()
        fn(p)
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.mean(t))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--root", default=str(DATA / "food-101"))
    ap.add_argument("--label", default="full_size", help="dataset variant label (e.g. resized256)")
    args = ap.parse_args()
    torch.set_num_threads(1)

    from pathlib import Path
    items = [p for p, _ in read_split(Path(args.root), "train")]
    random.Random(0).shuffle(items)
    items = items[: args.n]
    data = {p: Path(p).read_bytes() for p in items}  # warm the page cache for decode-only stages
    t_float = make_transform(True, "float_cpu")
    t_uint8 = make_transform(True, "uint8_gpu")

    def pil_decode(p):
        with Image.open(p) as im:
            return im.convert("RGB")

    stages = {
        "read_bytes": lambda p: Path(p).read_bytes(),
        "decode_pil": pil_decode,
        "decode_torchvision": lambda p: decode_jpeg(torch.frombuffer(bytearray(data[p]), dtype=torch.uint8)),
        "decode+transform_float_cpu": lambda p: t_float(pil_decode(p)),
        "decode+transform_uint8": lambda p: t_uint8(pil_decode(p)),
    }
    fp = fingerprint()
    sizes = [Image.open(p).size for p in items[:200]]
    mean_px = float(np.mean([w * h for w, h in sizes]))
    rows = []
    for name, fn in stages.items():
        med, mean = per_image_ms(fn, items)
        rows.append({"variant": args.label, "stage": name, "ms_median": med, "ms_mean": mean,
                     "images_per_s_per_core": 1e3 / mean, "mean_pixels": mean_px,
                     "mean_kb": float(np.mean([len(b) for b in data.values()]) / 1024),
                     "git_sha": fp["git_sha"]})
        print(f"{name:28s} {med:6.2f} ms median  -> {1e3 / mean:6.1f} img/s per core")
    append_rows(raw_dir() / "machine_decode.csv", rows)


if __name__ == "__main__":
    main()
