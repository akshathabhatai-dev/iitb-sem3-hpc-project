"""Read every Food-101 JPEG and every shard once so "warm cache" runs really are warm.

    uv run python -m tools.warm_cache

With 64 GB RAM the 5 GB of JPEGs and the 2.4 GB of shards fit in the Windows standby list
(file cache), but Windows drops them again over time (found cold the morning after a session).
The first Step 1 naive run read partly cold files (73 vs ~80 img/s for later
repeats), so suites that measure warm-cache behaviour call this first, and so does every
profiling session (docs/GUIDE_resnet50.md §2). Without the shards, the first stage-2b repeat
of a suite would read them from disk and the later ones from RAM. Reads
use a thread pool; prints the achieved rate, which doubles as a crude
cold-read throughput number the first time it runs after a flush.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from hpc import DATA


def _read(path) -> int:
    with open(path, "rb") as f:
        return len(f.read())


TARGETS = [
    (DATA / "food-101" / "images", "*/*.jpg"),   # per-file JPEGs: stages 0-2a
    (DATA / "food-101-256" / "shards", "*.tar"),  # pre-resized shards: stage 2b onwards
]


def warm(targets=TARGETS, threads: int = 16) -> float:
    files = [p for root, pattern in targets if root.exists() for p in sorted(root.glob(pattern))]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        total = sum(pool.map(_read, files, chunksize=256))
    dt = time.perf_counter() - t0
    print(f"warm_cache: {len(files)} files, {total / 2**30:.2f} GiB in {dt:.1f}s "
          f"({total / 2**20 / dt:.0f} MiB/s)", flush=True)
    return dt


if __name__ == "__main__":
    warm()
