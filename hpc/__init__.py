"""Training-performance study harness (Project 1 + Project 5).

Importing the package pins the Inductor/Triton compiler caches to a space-free
path: the project directory contains spaces, which some compiler toolchains
mishandle. The caches persist across runs so compile time can be excluded from
benchmarks and reported separately.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"

_CACHE = Path.home() / ".cache" / "hpc-train-opt"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE / "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(_CACHE / "triton"))
# Datasets and model weights live in the git-ignored data/ dir (tools/prepare_data.py fills it).
os.environ.setdefault("HF_HOME", str(DATA / "hf"))
# Runs use the cached weights/datasets only: no network calls mid-experiment.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
