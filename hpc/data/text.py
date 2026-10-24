"""SST-2 text pipelines for BERT-base.

[data] keys (see configs/bert/baseline.toml):
    source       on_the_fly | pretokenized | synthetic_gpu
                 on_the_fly    -> tokenise each sentence inside __getitem__ (baseline)
                 pretokenized  -> tokenise the whole split once, batched, cached as Arrow
                 synthetic_gpu -> one random batch on the GPU (tools/max_batch.py: memory, not speed)
    max_length   128 (truncation limit; also the fixed pad length when padding = "max_length")
    padding      max_length -> every sequence padded to max_length (baseline; fixed shapes)
                 dynamic    -> each batch padded to its longest sequence, rounded up to pad_multiple
                 buckets    -> length-sorted batches padded to the smallest bucket that fits
    pad_multiple 8 (tensor-core friendly; Lec 3)
    buckets      [16, 32, 64, 128] (few static shapes: compile/CUDA-graph friendly)
    num_workers, persistent_workers, prefetch_factor, pin_memory

Windows spawns DataLoader workers, so collate functions and samplers are module-level classes.
"""

from __future__ import annotations

import math
import os
import random

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_ID = "google-bert/bert-base-uncased"
SPLITS = {"train": "train", "test": "validation"}  # SST-2 test labels are hidden
PAD_ID = 0  # bert-base-uncased [PAD]
SOURCES = ("on_the_fly", "pretokenized", "synthetic_gpu")


def _source(data_cfg: dict) -> str:
    source = data_cfg.get("source", "on_the_fly")
    if source not in SOURCES:  # fail loudly: an unknown value must not silently become another pipeline
        raise ValueError(f"unknown data.source {source!r}; expected one of {SOURCES}")
    return source


def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_ID)


def _split(split: str):
    from datasets import load_dataset
    return load_dataset("nyu-mll/glue", "sst2", split=SPLITS[split])


class SST2OnTheFly(Dataset):
    """Tokenises one sentence per __getitem__, padded to max_length: the naive pattern."""

    def __init__(self, sentences: list[str], labels: list[int], max_length: int):
        self.sentences, self.labels, self.max_length = sentences, labels, max_length
        self.tok = None  # created lazily so each worker builds its own tokenizer

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        if self.tok is None:
            self.tok = _tokenizer()
        enc = self.tok(self.sentences[i], padding="max_length", truncation=True,
                       max_length=self.max_length, return_tensors="pt")
        return {"input_ids": enc["input_ids"][0], "attention_mask": enc["attention_mask"][0],
                "labels": self.labels[i]}


def pretokenized(split: str, max_length: int, pad: bool = True):
    """Tokenise the split once (batched fast tokenizer) and cache it as Arrow.

    An explicit cache file is needed: `datasets` cannot fingerprint the tokenizer closure
    deterministically, so without it the map silently re-runs in every process.
    """
    import datasets
    from hpc import DATA
    datasets.disable_progress_bars()
    tok = _tokenizer()
    padding = "max_length" if pad else False
    cache = DATA / "hf" / "sst2_tokenized" / f"{split}_{max_length}_{'pad' if pad else 'nopad'}.arrow"
    cache.parent.mkdir(parents=True, exist_ok=True)
    ds = _split(split).map(lambda b: tok(b["sentence"], padding=padding, truncation=True,
                                         max_length=max_length), batched=True,
                           cache_file_name=str(cache), load_from_cache_file=True)
    ds = ds.rename_column("label", "labels")
    ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


class PadCollate:
    """Pad a list of variable-length samples to a batch length chosen by the padding policy."""

    def __init__(self, multiple: int = 8, buckets: list[int] | None = None):
        self.multiple, self.buckets = multiple, sorted(buckets) if buckets else None

    def target_length(self, longest: int) -> int:
        if self.buckets:
            return next((b for b in self.buckets if b >= longest), self.buckets[-1])
        return int(math.ceil(longest / self.multiple) * self.multiple)

    def __call__(self, batch: list[dict]) -> dict:
        length = self.target_length(max(len(b["input_ids"]) for b in batch))
        ids = torch.full((len(batch), length), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(batch), length), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = b["input_ids"]
            mask[i, :n] = b["attention_mask"]
        return {"input_ids": ids, "attention_mask": mask,
                "labels": torch.tensor([int(b["labels"]) for b in batch])}


class LengthBucketSampler(Sampler):
    """Batches of similar length without giving up randomness.

    Each epoch: shuffle all indices, cut into chunks of ``chunk_batches`` batches, sort
    each chunk by length, slice into batches, then shuffle the batch order.
    """

    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool, seed: int,
                 drop_last: bool, chunk_batches: int = 50):
        self.lengths, self.batch_size, self.shuffle = lengths, batch_size, shuffle
        self.seed, self.drop_last, self.chunk = seed, drop_last, chunk_batches * batch_size
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(idx)
        batches = []
        for c in range(0, len(idx), self.chunk):
            chunk = sorted(idx[c:c + self.chunk], key=self.lengths.__getitem__)
            batches += [chunk[i:i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        n = len(self.lengths)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)


class SyntheticText:
    """The same random batch forever, resident on the GPU (no loader, no H2D)."""

    def __init__(self, batch_size: int, max_length: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        b = {"input_ids": torch.randint(1000, 30000, (batch_size, max_length), generator=g),
             "attention_mask": torch.ones(batch_size, max_length, dtype=torch.long),
             "labels": torch.randint(0, 2, (batch_size,), generator=g)}
        self.batch = {k: v.cuda() for k, v in b.items()}

    def __iter__(self):
        while True:
            yield self.batch


class ToDevice:
    def __init__(self, data_cfg: dict, compute_cfg: dict | None = None, train: bool = True):
        self.non_blocking = bool(data_cfg.get("pin_memory"))

    def __call__(self, batch: dict) -> dict:
        return {k: v.cuda(non_blocking=self.non_blocking) for k, v in batch.items()}


def forever(loader):
    while True:
        yield from loader


def possible_lengths(data_cfg: dict) -> list[int]:
    """Every padded sequence length this config can produce (for the per-length FLOP cache)."""
    max_length = data_cfg.get("max_length", 128)
    padding = data_cfg.get("padding", "max_length")
    if padding == "buckets":
        return sorted(data_cfg.get("buckets", [16, 32, 64, 128]))
    if padding == "dynamic":
        m = data_cfg.get("pad_multiple", 8)
        return list(range(m, max_length + 1, m))
    return [max_length]


def build_loader(cfg: dict, split: str) -> DataLoader:
    d, run = cfg["data"], cfg["run"]
    train = split == "train"
    max_length = d.get("max_length", 128)
    padding = d.get("padding", "max_length")
    seed = run.get("seed", 0)
    kw = dict(num_workers=d.get("num_workers", 0), pin_memory=bool(d.get("pin_memory")))
    if kw["num_workers"] > 0:
        kw.update(persistent_workers=bool(d.get("persistent_workers")),
                  prefetch_factor=d.get("prefetch_factor", 2))
    if _source(d) == "on_the_fly":
        raw = _split(split)
        ds = SST2OnTheFly(list(raw["sentence"]), list(raw["label"]), max_length)
    elif padding == "max_length":
        ds = pretokenized(split, max_length)
    else:
        ds = pretokenized(split, max_length, pad=False)
        collate = PadCollate(d.get("pad_multiple", 8), d.get("buckets") if padding == "buckets" else None)
        if padding == "buckets":
            lengths = [len(x) for x in ds.with_format(None)["input_ids"]]
            sampler = LengthBucketSampler(lengths, run["batch_size"], shuffle=train, seed=seed, drop_last=train)
            return DataLoader(ds, batch_sampler=sampler, collate_fn=collate, **kw)
        return DataLoader(ds, batch_size=run["batch_size"], shuffle=train, drop_last=train, collate_fn=collate,
                          generator=torch.Generator().manual_seed(seed), **kw)
    return DataLoader(ds, batch_size=run["batch_size"], shuffle=train, drop_last=train,
                      generator=torch.Generator().manual_seed(seed), **kw)


def make_source(cfg: dict, split: str = "train", **_):
    d, run = cfg["data"], cfg["run"]
    if _source(d) == "synthetic_gpu":
        it = iter(SyntheticText(run["batch_size"], d.get("max_length", 128), run.get("seed", 0)))
    else:
        it = forever(build_loader(cfg, split))
    return it, ToDevice(d)
