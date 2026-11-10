"""TOML experiment configs with inheritance.

Files are named after the proposal's stages (``stage<N><letter>_<change>.toml``).
Each one names its parent via ``inherits`` and overrides only what changes, so
the diff between stages *is* the optimisation. ``inherits`` may also be a list,
merged left to right before the file's own keys.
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
    """Load a config file, or an inline composition ``"a.toml + b.toml[compute]"`` (merged left to right).

    A ``[section]`` suffix keeps only that table of the resolved file, so one stage's
    data pipeline can run under another stage's compute without a file of its own
    (the data x compute matrix in configs/suites/final_matrix.toml).
    """
    if isinstance(path, str) and "+" in path:
        parts = [p.strip() for p in path.split("+")]
        cfg: dict = {}
        names = []
        for p in parts:
            file, _, section = p.removesuffix("]").partition("[")
            part = {k: v for k, v in load(file).items() if k != "meta"}
            if section:
                part = {section: part[section]}
            cfg = _merge(cfg, part)
            names.append(Path(file).stem + (f"[{section}]" if section else ""))
        cfg["meta"] = {"name": "+".join(names), "file": " + ".join(parts)}
        return cfg
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()  # step1/ configs reference their parent as ../baseline.toml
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


def ancestors(name: str) -> list[str]:
    """The stages a config inherits from, nearest first: "resnet50/stage1b_prefetch" ->
    ["resnet50/stage1a_workers", "resnet50/baseline"]. Names are paths under configs/ without .toml.

    Used to compare each stage with the one before it. Follows the last entry of a list-valued
    `inherits`. Compositions ("a + b") and missing files (the removed Step-1 configs) give [].
    """
    if "+" in name:
        return []
    configs = ROOT / "configs"
    out: list[str] = []
    path = configs / f"{name}.toml"
    while path.exists() and len(out) < 50:
        with open(path, "rb") as f:
            parent = tomllib.load(f).get("inherits")
        if isinstance(parent, list):
            parent = parent[-1] if parent else None
        if not parent:
            break
        path = (path.parent / parent).resolve()
        out.append(path.relative_to(configs.resolve()).with_suffix("").as_posix())
    return out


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
