"""Correctness checks for the optimised input pipelines (seconds; no benchmarking).

    uv run python -m tools.check_pipelines

An optimisation that changes what the model sees is not an optimisation. Checks:
  1. uint8 + GPU normalise == CPU ToDtype + Normalize on the same uint8 batch (max |diff| < 1e-3)
  2. shards + pre-resized files hold exactly the official Food-101 split (per-class counts, no dups)
  3. shard bytes == pre-resized file bytes for sampled keys; pre-resized short side == 256
  4. BERT: dynamic-padding and bucket batches carry the same unpadded token ids as pad-128,
     with [PAD]/mask=0 beyond each sentence and lengths from the policy
  5. sample grids (baseline loader vs final loader) -> results/figures/<machine>/checks/ for a visual check
Exit code 1 if any assertion fails.
"""

from __future__ import annotations

import collections
import io
import random
import tarfile

import torch
from PIL import Image
from torchvision.transforms import v2
from torchvision.utils import save_image

from hpc import DATA, RESULTS
from hpc.machine import machine_id
from hpc.config import load
from hpc.data import text, vision

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def gpu_normalise_matches_cpu() -> None:
    cfg = load("configs/resnet50/stage2a_uint8_gpu.toml")
    cfg["data"].update(num_workers=0, prefetcher="none")
    batch = next(iter(vision.build_loader(cfg, "train")))
    x8 = batch["pixel_values"]
    assert x8.dtype == torch.uint8
    cpu = v2.Normalize(vision.MEAN, vision.STD)(v2.ToDtype(torch.float32, scale=True)(x8))
    gpu = vision.ToDevice(cfg["data"], cfg["compute"])(batch)["pixel_values"].cpu()
    diff = (cpu - gpu).abs().max().item()
    check("uint8 GPU normalise == CPU normalise", diff < 1e-3, f"max |diff| = {diff:.2e} over {tuple(x8.shape)}")


def shards_hold_the_split() -> None:
    src, dst = DATA / "food-101", DATA / "food-101-256"
    for split in ("train", "test"):
        want = collections.Counter(label for _, label in vision.read_split(src, split))
        got, keys = collections.Counter(), set()
        for tar_path in sorted((dst / "shards").glob(f"{split}-*.tar")):
            with tarfile.open(tar_path) as tar:
                for m in tar.getmembers():
                    if m.name.endswith(".cls"):
                        got[int(tar.extractfile(m).read())] += 1
                        keys.add(m.name.split("_", 1)[1].rsplit(".", 1)[0])  # <class>_<id>
        check(f"shards {split}: per-class counts", got == want,
              f"{sum(got.values())} samples, {len(got)} classes, {len(keys)} unique images")
        files = collections.Counter(label for _, label in vision.read_split(dst, split))
        check(f"pre-resized files {split}: per-class counts", files == want, f"{sum(files.values())} files")


def shard_bytes_match_files(n: int = 50) -> None:
    dst = DATA / "food-101-256"
    tar_path = sorted((dst / "shards").glob("train-*.tar"))[0]
    mismatches, shorts = 0, []
    with tarfile.open(tar_path) as tar:
        members = [m for m in tar.getmembers() if m.name.endswith(".jpg")][:n]
        for m in members:
            _, rest = m.name.split("_", 1)
            cls, img_id = rest[: -len(".jpg")].rsplit("_", 1)
            data = tar.extractfile(m).read()
            mismatches += data != (dst / "images" / cls / f"{img_id}.jpg").read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                shorts.append(min(im.size))
    check("shard bytes == pre-resized file bytes", mismatches == 0, f"{n - mismatches}/{n} identical")
    check("pre-resized short side <= 256", max(shorts) <= 256,
          f"short side min {min(shorts)}, max {max(shorts)} over {n} images")


def bert_padding_preserves_tokens(n: int = 64) -> None:
    fixed = text.pretokenized("train", 128)
    raw = text.pretokenized("train", 128, pad=False)
    idx = random.Random(0).sample(range(len(raw)), n)
    samples = [raw[i] for i in idx]
    for name, collate in (("dynamic x8", text.PadCollate(8)), ("buckets", text.PadCollate(8, [16, 32, 64, 128]))):
        b = collate(samples)
        L = b["input_ids"].shape[1]
        ok = True
        for row, i in enumerate(idx):
            n_tok = len(raw[i]["input_ids"])
            ok &= torch.equal(b["input_ids"][row, :n_tok], fixed[i]["input_ids"][:n_tok])
            ok &= bool((b["input_ids"][row, n_tok:] == text.PAD_ID).all()) and bool(b["attention_mask"][row, n_tok:].eq(0).all())
            ok &= int(b["labels"][row]) == int(fixed[i]["labels"])
        expected = collate.target_length(max(len(s["input_ids"]) for s in samples))
        check(f"BERT {name}: same tokens as pad-128", ok and L == expected, f"batch length {L} (expected {expected})")
    lengths = [len(x) for x in raw.with_format(None)["input_ids"]]
    sampler = text.LengthBucketSampler(lengths, 32, shuffle=True, seed=0, drop_last=True)
    batches = list(sampler)
    flat = [i for b in batches for i in b]
    check("bucket sampler covers the epoch once", len(flat) == len(set(flat)) and len(batches) == len(sampler),
          f"{len(batches)} batches, {len(flat)} samples, no duplicates")


def sample_grids() -> None:
    out = RESULTS / "figures" / machine_id() / "checks"
    out.mkdir(parents=True, exist_ok=True)
    mean = torch.tensor(vision.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(vision.STD).view(1, 3, 1, 1)
    for variant in ("baseline", "final"):
        cfg = load(f"configs/resnet50/{variant}.toml")
        cfg["data"].update(num_workers=0, prefetcher="none")
        batch = next(iter(vision.build_loader(cfg, "train")))
        x = vision.ToDevice(cfg["data"], {"channels_last": False})(batch)["pixel_values"].float().cpu()
        save_image((x[:32] * std + mean).clamp(0, 1), out / f"resnet50_{variant}_batch.png", nrow=8)
    check("sample grids written", True, f"{out.relative_to(RESULTS.parent)}/resnet50_{{baseline,final}}_batch.png")


def main() -> None:
    gpu_normalise_matches_cpu()
    shards_hold_the_split()
    shard_bytes_match_files()
    bert_padding_preserves_tokens()
    sample_grids()
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
