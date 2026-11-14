"""Food-101 image pipelines, from the deliberately naive baseline to tuned variants.

[data] keys (see configs/resnet50/baseline.toml):
    root         food-101 (original, full-size JPEGs) | food-101-256 (pre-resized, tools/build_shards.py)
    source       files    -> one JPEG file per sample (baseline)
                 shards   -> WebDataset tar shards, read sequentially by workers in parallel
                 replay_gpu    -> one real batch replayed from GPU memory (stall-ladder S0; the GPU's demand)
                 synthetic_gpu -> one random batch on the GPU (tools/max_batch.py: memory, not speed)
    num_workers, persistent_workers, prefetch_factor, pin_memory
    transfer     float_cpu  -> ToDtype + Normalize on CPU, float32 crosses PCIe (baseline)
                 uint8_gpu  -> uint8 crosses PCIe, cast + normalise on GPU (4x fewer bytes)
    prefetcher   none | stream  (side CUDA stream overlaps H2D with compute)

Windows spawns DataLoader workers, so everything handed to a worker must pickle:
callables here are module-level classes/functions, never lambdas.
"""

from __future__ import annotations

import io
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from hpc import DATA

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def data_root(cfg: dict) -> Path:
    return DATA / cfg["data"].get("root", "food-101")


def read_split(root: Path, split: str) -> list[tuple[str, int]]:
    """Official Food-101 split: meta/{train,test}.txt list 'class/id' entries."""
    classes = (root / "meta" / "classes.txt").read_text().split()
    index = {c: i for i, c in enumerate(classes)}
    names = (root / "meta" / f"{split}.txt").read_text().split()
    return [(str(root / "images" / f"{n}.jpg"), index[n.split("/")[0]]) for n in names]


def split_size(cfg: dict, split: str) -> int:
    return len((data_root(cfg) / "meta" / f"{split}.txt").read_text().split())


def make_transform(train: bool, transfer: str) -> v2.Compose:
    ops = ([v2.RandomResizedCrop(IMAGE_SIZE, antialias=True), v2.RandomHorizontalFlip()] if train
           else [v2.Resize(256, antialias=True), v2.CenterCrop(IMAGE_SIZE)])
    ops.append(v2.PILToTensor())
    if transfer == "float_cpu":
        ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    return v2.Compose(ops)


class Food101Files(Dataset):
    """One JPEG file per sample, decoded with PIL: the classic per-file pipeline."""

    def __init__(self, items: list[tuple[str, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        path, label = self.items[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return {"pixel_values": self.transform(img), "labels": label}


class ShardSample:
    """WebDataset sample {"jpg": bytes, "cls": bytes} -> training sample (pickles to workers)."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, sample: dict) -> dict:
        with Image.open(io.BytesIO(sample["jpg"])) as im:
            img = im.convert("RGB")
        return {"pixel_values": self.transform(img), "labels": int(sample["cls"])}


def shard_urls(root: Path, split: str) -> list[str]:
    # explicit file: scheme -- webdataset would read "D:/..." as a URL with scheme "d"
    return ["file:" + p.as_posix() for p in sorted((root / "shards").glob(f"{split}-*.tar"))]


def build_shard_dataset(root: Path, split: str, transform, train: bool, seed: int):
    import webdataset as wds
    urls = shard_urls(root, split)
    if not urls:
        raise FileNotFoundError(f"no shards in {root / 'shards'}; run tools/build_shards.py")
    ds = wds.WebDataset(urls, shardshuffle=len(urls) if train else False, seed=seed,
                        workersplitter=wds.split_by_worker, nodesplitter=wds.single_node_only,
                        empty_check=False)
    if train:
        ds = ds.shuffle(1000, seed=seed)
    return ds.map(ShardSample(transform))


class SyntheticBatches:
    """The same random batch forever, resident on the GPU (no loader, no H2D)."""

    def __init__(self, batch_size: int, transfer: str, seed: int):
        g = torch.Generator().manual_seed(seed)
        if transfer == "uint8_gpu":
            x = torch.randint(0, 256, (batch_size, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8, generator=g)
        else:
            x = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, generator=g)
        y = torch.randint(0, 101, (batch_size,), generator=g)
        self.batch = {"pixel_values": x.cuda(), "labels": y.cuda()}

    def __iter__(self):
        while True:
            yield self.batch


class ToDevice:
    """Host batch -> GPU batch: copy, optional uint8 cast/normalise, optional NHWC."""

    def __init__(self, data_cfg: dict, compute_cfg: dict, train: bool = True):
        self.non_blocking = bool(data_cfg.get("pin_memory"))
        self.gpu_normalize = data_cfg.get("transfer") == "uint8_gpu"
        self.channels_last = bool(compute_cfg.get("channels_last"))
        self.mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1) * 255
        self.std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1) * 255

    def __call__(self, batch: dict) -> dict:
        x = batch["pixel_values"].cuda(non_blocking=self.non_blocking)
        y = batch["labels"].cuda(non_blocking=self.non_blocking)
        if self.gpu_normalize:
            x = x.float().sub_(self.mean).div_(self.std)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return {"pixel_values": x, "labels": y}


class StreamPrefetcher:
    """Copies batch i+1 to the GPU on a side stream while batch i computes (NVIDIA Apex pattern).

    Order matters: ``wait_stream`` waits for everything queued on the side stream so far, so the compute stream must
    wait *before* batch i+1's copy is queued. Waiting after it (the 2026-11-10 stage 1b runs) made every step wait for
    the next batch's copy, which with a per-step ``loss.item()`` serialises copy and compute
    (docs/plan/2026-11-14-stream-prefetcher-wait-order.md).
    """

    def __init__(self, it, to_device: ToDevice):
        self.it, self.to_device = it, to_device
        self.stream = torch.cuda.Stream()
        self._preload()

    def _preload(self) -> None:
        cpu_batch = next(self.it)
        with torch.cuda.stream(self.stream):
            self.next_batch = self.to_device(cpu_batch)

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        cur = torch.cuda.current_stream()
        cur.wait_stream(self.stream)  # only batch i's copy is queued here
        batch = self.next_batch
        for t in batch.values():
            t.record_stream(cur)  # memory allocated on the side stream, used on the compute stream
        self._preload()  # batch i+1's copy now overlaps batch i's compute
        return batch

    @staticmethod
    def wait(batch: dict) -> dict:
        """``to_device`` for prefetched batches: already on the GPU, the wait happened in ``__next__``."""
        return batch


def forever(loader):
    while True:
        yield from loader


def build_loader(cfg: dict, split: str, items: list | None = None) -> DataLoader:
    """DataLoader for the configured storage format. ``items`` (a file list) forces per-file reads."""
    d, run = cfg["data"], cfg["run"]
    train = split == "train"
    root = data_root(cfg)
    transform = make_transform(train, d.get("transfer", "float_cpu"))
    source = d.get("source", "files")
    seed = run.get("seed", 0)
    streaming = source == "shards" and items is None
    if streaming:
        ds = build_shard_dataset(root, split, transform, train, seed)
    elif items is not None or source in ("files", "replay_gpu"):
        ds = Food101Files(items if items is not None else read_split(root, split), transform)
    else:
        raise ValueError(f"unknown data.source {source!r}")
    kw = dict(batch_size=run["batch_size"], drop_last=train,
              num_workers=d.get("num_workers", 0), pin_memory=bool(d.get("pin_memory")))
    if not streaming:  # shards shuffle internally (shard order + sample buffer)
        kw.update(shuffle=train, generator=torch.Generator().manual_seed(seed))
    if kw["num_workers"] > 0:
        kw.update(persistent_workers=bool(d.get("persistent_workers")),
                  prefetch_factor=d.get("prefetch_factor", 2))
    return DataLoader(ds, **kw)


def make_source(cfg: dict, split: str = "train", items: list | None = None):
    """Return (iterator over device-ready-or-host batches, to_device fn)."""
    d, run = cfg["data"], cfg["run"]
    to_device = ToDevice(d, cfg["compute"], train=split == "train")
    source = d.get("source", "files")
    if source == "synthetic_gpu":
        it = iter(SyntheticBatches(run["batch_size"], d.get("transfer", "float_cpu"), seed=run.get("seed", 0)))
    elif source == "replay_gpu":
        from hpc.data import Replay
        it = iter(Replay(next(iter(build_loader(cfg, split, items)))))
    elif source in ("files", "shards"):
        it = forever(build_loader(cfg, split, items))
    else:
        raise ValueError(f"unknown data.source {source!r}")
    if d.get("prefetcher", "none") == "stream":
        pf = StreamPrefetcher(it, to_device)
        return pf, pf.wait
    return it, to_device
