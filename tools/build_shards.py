"""Pre-process Food-101 once into the storage formats the data ladder compares.

    uv run python -m tools.build_shards [--short-side 256] [--quality 90] [--workers 16]

One parallel pass over train and test (multiprocessing; the "do the work once"
optimisation) resizes every image so its short side is 256 px (images already
smaller are kept byte-identical) and writes:

    data/food-101-256/shards/<split>-NNNNN.tar   WebDataset tar shards (stage2b_shards training input)
    data/food-101-256/images/<class>/<id>.jpg    the same JPEGs per file (evaluation reads these)
    data/food-101-256/meta/                       copy of the official split lists

Train samples are shuffled once (seeded) before sharding so every shard
mixes classes. Build time and size are logged to results/raw/<machine>/build_shards.csv:
it is the one-off cost the faster loaders amortise.
"""

from __future__ import annotations

import argparse
import io
import random
import shutil
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

from hpc import DATA
from hpc.machine import raw_dir
from hpc.data.vision import read_split
from hpc.results import append_rows

SRC = DATA / "food-101"
DST = DATA / "food-101-256"


def resize_jpeg(args: tuple[str, int, int]) -> tuple[str, bytes, int]:
    """Worker: (path, short_side, quality) -> (path, jpeg bytes, original size)."""
    path, short, quality = args
    raw = Path(path).read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        if min(w, h) <= short:
            return path, raw, len(raw)  # already small enough: keep the original bytes
        scale = short / min(w, h)
        img = im.convert("RGB").resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return path, buf.getvalue(), len(raw)


def add_member(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def build_split(split: str, short: int, quality: int, shard_size: int, workers: int, seed: int) -> dict:
    items = read_split(SRC, split)
    if split == "train":
        random.Random(seed).shuffle(items)
    labels = dict(items)
    (DST / "shards").mkdir(parents=True, exist_ok=True)
    for old in (DST / "shards").glob(f"{split}-*.tar"):
        old.unlink()

    t0 = time.perf_counter()
    src_bytes, dst_bytes = 0, 0
    tar = None
    with Pool(workers) as pool:
        jobs = ((p, short, quality) for p, _ in items)
        for i, (path, data, orig) in enumerate(pool.imap(resize_jpeg, jobs, chunksize=64)):
            rel = Path(path).relative_to(SRC / "images")  # <class>/<id>.jpg
            label = labels[path]
            out = DST / "images" / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            if i % shard_size == 0:
                if tar:
                    tar.close()
                tar = tarfile.open(DST / "shards" / f"{split}-{i // shard_size:05d}.tar", "w")
            key = f"{i:06d}_{rel.parent.name}_{rel.stem}"  # no dots: WebDataset groups by key
            add_member(tar, f"{key}.jpg", data)
            add_member(tar, f"{key}.cls", str(label).encode())
            src_bytes += orig
            dst_bytes += len(data)
        if tar:
            tar.close()
    seconds = time.perf_counter() - t0
    row = {"split": split, "images": len(items), "seconds": seconds, "images_per_s": len(items) / seconds,
           "src_gib": src_bytes / 2**30, "dst_gib": dst_bytes / 2**30, "short_side": short, "quality": quality,
           "shards": len(list((DST / "shards").glob(f"{split}-*.tar"))), "workers": workers}
    print(f"{split}: {len(items)} images in {seconds:.0f}s ({row['images_per_s']:.0f}/s), "
          f"{row['src_gib']:.2f} -> {row['dst_gib']:.2f} GiB, {row['shards']} shards", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--short-side", type=int, default=256)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    (DST / "meta").mkdir(parents=True, exist_ok=True)
    for f in ("classes.txt", "train.txt", "test.txt"):
        shutil.copy2(SRC / "meta" / f, DST / "meta" / f)
    rows = [build_split(s, args.short_side, args.quality, args.shard_size, args.workers, args.seed)
            for s in ("train", "test")]
    append_rows(raw_dir() / "build_shards.csv", rows)


if __name__ == "__main__":
    main()
