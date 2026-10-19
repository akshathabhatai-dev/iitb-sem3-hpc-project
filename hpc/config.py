"""TOML experiment configs with inheritance and overlays.

Each ladder rung is a small file that names its parent via ``inherits`` and
overrides only what changes, so the diff between rungs *is* the optimisation.

``inherits`` may also be a list, merged left to right before the file's own
keys: ``inherits = ["r3_uint8_gpu.toml", "overlays/compute_bf16_nhwc.toml"]``
puts any data rung on any compute level (the data x compute matrix, and the
Project-5-only scope, are built this way).
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

from hpc import ROOT


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: str | Path) -> dict:
    """Load a config file, or an inline composition ``"a.toml + b.toml"`` (merged left to right).

    Compositions put a data rung on a compute overlay without a file of their own
    (the data x compute matrix in configs/suites/final_matrix.toml).
    """
    if isinstance(path, str) and "+" in path:
        parts = [p.strip() for p in path.split("+")]
        cfg: dict = {}
        for p in parts:
            cfg = _merge(cfg, {k: v for k, v in load(p).items() if k != "meta"})
        cfg["meta"] = {"name": "+".join(Path(p).stem for p in parts),
                       "file": " + ".join(Path(p).as_posix() for p in parts)}
        return cfg
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()  # parents may be referenced as ../x.toml from matrix/ and p5/
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    parents = cfg.pop("inherits", None) or []
    if isinstance(parents, str):
        parents = [parents]
    merged: dict = {}
    for parent in parents:
        merged = _merge(merged, {k: v for k, v in load(path.parent / parent).items() if k != "meta"})
    cfg = _merge(merged, cfg)
    cfg.setdefault("meta", {})
    cfg["meta"]["name"] = path.stem
    cfg["meta"]["file"] = path.relative_to(ROOT).as_posix()
    return cfg


def config_hash(cfg: dict) -> str:
    body = {k: v for k, v in cfg.items() if k != "meta"}
    return hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()[:10]


def flatten(cfg: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in cfg.items():
        if k == "meta" and not prefix:
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out
