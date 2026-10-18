"""Read every Food-101 image once so "warm cache" runs really are warm.

    uv run python -m tools.warm_cache

With 64 GB RAM the 5 GB dataset fits in the Windows standby list (file cache).
The first Step 1 naive run read partly cold files (73 vs ~80 img/s for later
repeats), so suites that measure warm-cache behaviour call this first. Reads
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


def warm(root=DATA / "food-101" / "images", threads: int = 16) -> float:
    files = sorted(root.glob("*/*.jpg"))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        total = sum(pool.map(_read, files, chunksize=256))
    dt = time.perf_counter() - t0
    print(f"warm_cache: {len(files)} files, {total / 2**30:.2f} GiB in {dt:.1f}s "
          f"({total / 2**20 / dt:.0f} MiB/s)", flush=True)
    return dt


if __name__ == "__main__":
    warm()
