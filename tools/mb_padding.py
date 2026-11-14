"""BERT padding waste on SST-2 under each padding policy (CPU only, seconds).

    uv run python -m tools.mb_padding [--batch-size 32]

Tokenises the SST-2 train split, then simulates one epoch of batches for each
policy using the real batching code (hpc.data.text): fixed pad-to-128 (baseline),
dynamic padding to a multiple of 8, and length buckets 16/32/64/128. Reports the
fraction of computed tokens that are [PAD] -- compute spent on nothing -- and the
number of distinct shapes (which matters for torch.compile / CUDA graphs).

Outputs: results/raw/<machine>/padding.csv, results/raw/<machine>/padding_lengths.csv
"""

from __future__ import annotations

import argparse
import random

import numpy as np

from hpc.machine import raw_dir
from hpc.data.text import LengthBucketSampler, PadCollate, _split, _tokenizer
from hpc.results import append_rows

MAX_LEN = 128


def policy_stats(name: str, batches: list[list[int]], lengths: list[int], target) -> dict:
    padded = real = 0
    shapes = set()
    for b in batches:
        L = target(max(lengths[i] for i in b))
        shapes.add(L)
        padded += L * len(b)
        real += sum(lengths[i] for i in b)
    return {"policy": name, "batches": len(batches), "real_tokens": real, "padded_tokens": padded,
            "padded_frac": 1 - real / padded, "compute_vs_pad128": padded / (MAX_LEN * sum(len(b) for b in batches)),
            "distinct_shapes": len(shapes), "mean_padded_len": padded / sum(len(b) for b in batches)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    bs = args.batch_size

    tok = _tokenizer()
    sentences = list(_split("train")["sentence"])
    lengths = [min(len(x), MAX_LEN) for x in tok(sentences, truncation=True, max_length=MAX_LEN)["input_ids"]]
    print(f"SST-2 train: {len(lengths)} sentences; tokens mean {np.mean(lengths):.1f}, "
          f"median {np.median(lengths):.0f}, p95 {np.percentile(lengths, 95):.0f}, max {max(lengths)}")

    idx = list(range(len(lengths)))
    random.Random(args.seed).shuffle(idx)
    random_batches = [idx[i:i + bs] for i in range(0, len(idx) - bs + 1, bs)]
    bucket_batches = list(LengthBucketSampler(lengths, bs, shuffle=True, seed=args.seed, drop_last=True))
    rows = [
        policy_stats("pad_to_128", random_batches, lengths, lambda m: MAX_LEN),
        policy_stats("dynamic_x8", random_batches, lengths, PadCollate(8).target_length),
        policy_stats("buckets_16_32_64_128", bucket_batches, lengths, PadCollate(8, [16, 32, 64, 128]).target_length),
    ]
    for r in rows:
        print(f"{r['policy']:22s} padded {r['padded_frac']:5.1%}  compute vs pad-128 {r['compute_vs_pad128']:5.1%}  "
              f"mean length {r['mean_padded_len']:5.1f}  shapes {r['distinct_shapes']}")
    append_rows(raw_dir() / "padding.csv", rows)
    hist = np.bincount(lengths, minlength=MAX_LEN + 1)
    append_rows(raw_dir() / "padding_lengths.csv",
                [{"tokens": i, "sentences": int(c)} for i, c in enumerate(hist) if c])


if __name__ == "__main__":
    main()
