"""TOML experiment configs with single inheritance.

Each ladder rung is a small file that names its parent via ``inherits`` and
overrides only what changes, so the diff between rungs *is* the optimisation.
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
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    parent = cfg.pop("inherits", None)
    if parent:
        cfg = _merge(load(path.parent / parent), cfg)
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
