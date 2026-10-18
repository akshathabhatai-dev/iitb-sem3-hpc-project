"""Download and prepare all datasets and model weights (idempotent).

    uv run python -I tools/prepare_data.py --data-dir data

Stdlib-only for the Food-101 part so it can run in isolated mode (-I) against
untrusted downloads. Everything lands under --data-dir (git-ignored):

    data/raw/food-101.tar.gz     original ETH archive (md5-verified)
    data/food-101/images/...     101,000 per-file JPEGs (the naive baseline reads these)
    data/food-101/meta/          official train/test split lists
    data/hf/                     HF cache: SST-2, bert-base-uncased, timm resnet50.a1_in1k
"""

from __future__ import annotations

import argparse
import hashlib
import os
import tarfile
import time
import urllib.request
from pathlib import Path

FOOD101_URL = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
FOOD101_MD5 = "85eeb15f3717b99a5da872d97d918f87"  # same checksum torchvision uses


def md5sum(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def prepare_food101(data_dir: Path) -> None:
    archive = data_dir / "raw" / "food-101.tar.gz"
    target = data_dir / "food-101"
    if (target / "meta" / "train.txt").exists() and (target / "images").exists():
        n = sum(1 for _ in (target / "images").glob("*/*.jpg"))
        print(f"food-101 already extracted ({n} images)")
        return
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {FOOD101_URL} ...")
        urllib.request.urlretrieve(FOOD101_URL, archive)
    print("verifying md5 ...")
    digest = md5sum(archive)
    if digest != FOOD101_MD5:
        raise SystemExit(f"md5 mismatch for {archive}: {digest} != {FOOD101_MD5}")
    print(f"extracting to {data_dir} ...")
    t0 = time.perf_counter()
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(data_dir, filter="data")  # 'data' filter rejects unsafe paths/links
    print(f"extracted in {time.perf_counter() - t0:.0f}s")


def prepare_hf(data_dir: Path) -> None:
    os.environ.setdefault("HF_HOME", str(data_dir / "hf"))
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import timm

    sst2 = load_dataset("nyu-mll/glue", "sst2")
    print("sst2:", {k: len(v) for k, v in sst2.items()})
    AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-uncased", num_labels=2)
    print("bert-base-uncased cached")
    timm.create_model("resnet50.a1_in1k", pretrained=True)
    print("timm resnet50.a1_in1k cached")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--skip-food101", action="store_true")
    ap.add_argument("--skip-hf", action="store_true")
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    if not args.skip_food101:
        prepare_food101(data_dir)
    if not args.skip_hf:
        prepare_hf(data_dir)


if __name__ == "__main__":
    main()
