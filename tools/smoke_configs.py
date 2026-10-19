"""Smoke gate: does every variant run? (functional check only -- NOT benchmark data)

    uv run python -m tools.smoke_configs                 # everything (~45-60 min, mostly first compiles)
    uv run python -m tools.smoke_configs --only bert     # configs whose path contains "bert"
    uv run python -m tools.smoke_configs --keep          # keep the smoke CSV/run folders for debugging

For every config in configs/resnet50 and configs/bert (overlays excluded) plus every inline
composition in the suites ("a.toml + b.toml"), runs a few training steps with --force and
checks the result row (throughput > 0, steps taken, compiled configs actually compiled,
text configs report token accounting). Then a converge smoke (20 steps, 256 eval samples)
for baseline and final of both models. Smoke outputs are deleted afterwards (they are not
valid data); a pass/fail summary is written to results/notes/smoke_summary.md.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pandas as pd

from hpc import RESULTS, ROOT
from hpc.config import load

SMOKE_SET = ["bench.warmup_min_s=2", "bench.warmup_max_s=8", "bench.plateau_span_s=2",
             "bench.window_s=3", "bench.min_steps=3"]


def all_configs() -> list[str]:
    files = [p.relative_to(ROOT).as_posix() for model in ("resnet50", "bert")
             for p in sorted((ROOT / "configs" / model).rglob("*.toml")) if "overlays" not in p.parts]
    combos = []
    for suite in sorted((ROOT / "configs" / "suites").glob("*.toml")):
        combos += [c for c in tomllib.loads(suite.read_text())["configs"] if "+" in c and c not in combos]
    return files + combos


def check_row(row: pd.Series, cfg: dict) -> str:
    """Empty string if the row looks sane, else the reason."""
    if not row.get("samples_per_s", 0) > 0:
        return "no throughput"
    if row.get("steps", 0) < 3:
        return f"only {row.get('steps')} steps"
    if cfg["compute"].get("compile", "none") != "none" and not row.get("dynamo_unique_graphs", 0) > 0:
        return "compile requested but no graph compiled"
    if cfg["run"]["model"] == "bert" and not row.get("tokens_per_s", 0) > 0:
        return "no token accounting"
    return ""


def run_one(spec: str, timeout: int) -> dict:
    cfg = load(spec)
    t0 = time.perf_counter()
    cmd = [sys.executable, "-m", "hpc.train", "--config", spec, "--mode", "bench", "--suite", "smoke",
           "--force", "--set", *SMOKE_SET]
    try:
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=timeout)
        code, tail = res.returncode, (res.stdout + res.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        code, tail = -1, f"timeout after {timeout}s"
    out = {"config": spec, "seconds": round(time.perf_counter() - t0), "ok": False, "note": ""}
    csv = RESULTS / "raw" / "smoke.csv"
    if code == 0 and csv.exists():
        df = pd.read_csv(csv)
        rows = df[df["config_file"] == cfg["meta"]["file"]]
        if len(rows):
            row = rows.iloc[-1]
            out["samples_per_s"] = round(float(row["samples_per_s"]), 1)
            out["note"] = check_row(row, cfg)
            out["ok"] = not out["note"]
        else:
            out["note"] = "no result row"
    else:
        out["note"] = f"exit {code}: " + tail.strip().splitlines()[-1][:200] if tail.strip() else f"exit {code}"
        (RESULTS / "raw" / "smoke_failures").mkdir(parents=True, exist_ok=True)
        safe = cfg["meta"]["name"].replace("+", "_")
        (RESULTS / "raw" / "smoke_failures" / f"{safe}.log").write_text(tail, encoding="utf-8")
    return out


def converge_smoke(spec: str, timeout: int) -> dict:
    t0 = time.perf_counter()
    cmd = [sys.executable, "-m", "hpc.train", "--config", spec, "--mode", "converge", "--epochs", "1",
           "--max-steps", "20", "--eval-limit", "256", "--force"]
    try:
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=timeout)
        ok, note = res.returncode == 0, "" if res.returncode == 0 else (res.stdout + res.stderr)[-200:]
    except subprocess.TimeoutExpired:
        ok, note = False, "timeout"
    return {"config": f"converge: {spec}", "seconds": round(time.perf_counter() - t0), "ok": ok, "note": note}


def cleanup() -> None:
    shutil.rmtree(RESULTS / "raw" / "runs_smoke", ignore_errors=True)
    csv = RESULTS / "raw" / "smoke.csv"
    if csv.exists():
        for run_id in pd.read_csv(csv)["run_id"]:
            shutil.rmtree(RESULTS / "raw" / "runs" / run_id, ignore_errors=True)
        csv.unlink()
    conv = RESULTS / "raw" / "converge_smoke.csv"
    if conv.exists():
        for run_id in pd.read_csv(conv)["run_id"].unique():
            shutil.rmtree(RESULTS / "raw" / "runs" / run_id, ignore_errors=True)
        conv.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="substring filter on config paths")
    ap.add_argument("--keep", action="store_true", help="keep smoke outputs")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--skip-converge", action="store_true")
    args = ap.parse_args()

    specs = [s for s in all_configs() if not args.only or args.only in s]
    print(f"smoke: {len(specs)} configs", flush=True)
    results = []
    for i, spec in enumerate(specs, 1):
        r = run_one(spec, args.timeout)
        results.append(r)
        print(f"[{i}/{len(specs)}] {'PASS' if r['ok'] else 'FAIL'} {r['seconds']:4d}s  "
              f"{r.get('samples_per_s', '-')!s:>7}/s  {spec}  {r['note']}", flush=True)
    if not args.skip_converge:
        for model in ("resnet50", "bert"):
            for variant in ("baseline", "final"):
                spec = f"configs/{model}/{variant}.toml"
                if args.only and args.only not in spec:
                    continue
                r = converge_smoke(spec, args.timeout)
                results.append(r)
                print(f"{'PASS' if r['ok'] else 'FAIL'} {r['seconds']:4d}s  {r['config']}  {r['note']}", flush=True)

    passed = sum(r["ok"] for r in results)
    lines = ["# Smoke gate summary", "",
             f"{passed}/{len(results)} passed. Functional check only (a few steps under --force); "
             "these are NOT benchmark numbers.", "", "| config | result | seconds | note |", "|---|---|---|---|"]
    lines += [f"| `{r['config']}` | {'pass' if r['ok'] else 'FAIL'} | {r['seconds']} | {r['note']} |" for r in results]
    (RESULTS / "notes").mkdir(parents=True, exist_ok=True)
    (RESULTS / "notes" / "smoke_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not args.keep:
        cleanup()
    print(f"{passed}/{len(results)} passed; summary in results/notes/smoke_summary.md")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
