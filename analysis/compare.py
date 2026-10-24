"""Side-by-side comparison of two variants of one model.

    uv run python -m analysis.compare --model resnet50                  # baseline vs final
    uv run python -m analysis.compare --model bert --a stage2a_pretokenized --b final

Benchmark numbers: median over every row of that config in results/raw/variants.csv
(written by tools.profile --tool bench) and, if absent there, in any suite CSV.
Profile facts: the latest torch (HTA) and nsys runs under results/profiles/<variant>/<model>/.
"""

from __future__ import annotations

import argparse
import csv

import pandas as pd

from hpc import RESULTS
from hpc.config import config_hash, load

METRICS = [  # column, label, format
    ("samples_per_s", "throughput (samples/s)", "{:.1f}"),
    ("useful_tokens_per_s", "useful tokens/s", "{:,.0f}"),
    ("padded_token_frac", "padded token fraction", "{:.0%}"),
    ("step_ms_p50", "step time p50 (ms)", "{:.0f}"),
    ("step_ms_p95", "step time p95 (ms)", "{:.0f}"),
    ("data_wait_frac", "waiting for data", "{:.0%}"),
    ("gpu_span_frac", "GPU busy span", "{:.0%}"),
    ("achieved_tflops", "achieved TFLOPS", "{:.2f}"),
    ("pct_of_measured_peak", "% of measured peak", "{:.0f}"),
    ("cpu_core_s_per_sample", "CPU core-ms per sample", "{:.1f}"),
    ("peak_mem_reserved_mib", "peak VRAM (MiB)", "{:.0f}"),
    ("sm_clock_median", "SM clock (MHz)", "{:.0f}"),
    ("power_limit_mean_w", "GPU power limit (W)", "{:.1f}"),
]


def bench_rows(model: str, variant: str) -> pd.DataFrame:
    """Rows whose settings match the variant: matched by config hash, not file name, so e.g.
    baseline.toml also picks up the Step-1 runs recorded as r0_naive (same settings)."""
    h = config_hash(load(f"configs/{model}/{variant}.toml"))
    frames = []
    for path in [RESULTS / "raw" / "variants.csv", *sorted((RESULTS / "raw").glob("*.csv"))]:
        if not path.exists() or path.name.startswith(("machine_", "converge", "max_batch", "cpu_threads",
                                                       "build_", "loader_", "padding")):
            continue
        df = pd.read_csv(path)
        if "config_hash" in df and (df["config_hash"] == h).any():
            frames.append(df[df["config_hash"] == h].assign(source=path.stem))
            if path.name == "variants.csv":
                break
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def latest(model: str, variant: str, tool: str):
    base = RESULTS / "profiles" / variant / model / tool
    runs = sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []
    return runs[-1] if runs else None


def profile_facts(model: str, variant: str) -> dict:
    facts = {}
    t = latest(model, variant, "torch")
    if t and (t / "hta_temporal_breakdown.csv").exists():
        row = pd.read_csv(t / "hta_temporal_breakdown.csv").iloc[0]
        facts["GPU idle (HTA)"] = f"{row['idle_time_pctg']:.1f}%"
    if t and (t / "hta_idle_breakdown.csv").exists():
        idle = pd.read_csv(t / "hta_idle_breakdown.csv")
        host = idle[idle["idle_category"] == "host_wait"]["idle_time"].sum() / idle["idle_time"].sum()
        facts["idle that is host-wait"] = f"{host:.0%}"
    n = latest(model, variant, "nsys")
    if n:
        files = list(n.glob("*cuda_gpu_kern_sum*.csv"))
        if files:
            with open(files[0], newline="", encoding="utf-8", errors="replace") as f:
                rows = list(csv.DictReader(f))
            pct = next(c for c in rows[0] if c.startswith("Time"))
            for i, r in enumerate(sorted(rows, key=lambda r: -float(r[pct]))[:3], 1):
                facts[f"top kernel {i} (nsys)"] = f"{float(r[pct]):.0f}%  {r['Name'][:60]}"
            facts["kernels launched (nsys)"] = f"{sum(int(r['Instances']) for r in rows):,}"
    return facts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("resnet50", "bert"))
    ap.add_argument("--a", default="baseline")
    ap.add_argument("--b", default="final")
    args = ap.parse_args()

    ra, rb = bench_rows(args.model, args.a), bench_rows(args.model, args.b)
    print(f"## {args.model}: {args.a} vs {args.b}\n")
    print(f"benchmark runs: {args.a} = {len(ra)}, {args.b} = {len(rb)}\n")
    print(f"| metric | {args.a} | {args.b} | ratio |\n|---|---|---|---|")
    for col, label, fmt in METRICS:
        va = ra[col].median() if col in ra and ra[col].notna().any() else None
        vb = rb[col].median() if col in rb and rb[col].notna().any() else None
        if va is None and vb is None:
            continue
        if col == "cpu_core_s_per_sample":
            va, vb = (v * 1e3 if v is not None else None for v in (va, vb))
        ratio = f"{vb / va:.2f}x" if va and vb else ""
        print(f"| {label} | {fmt.format(va) if va is not None else 'n/a'} | "
              f"{fmt.format(vb) if vb is not None else 'n/a'} | {ratio} |")
    fa, fb = profile_facts(args.model, args.a), profile_facts(args.model, args.b)
    keys = list(dict.fromkeys([*fa, *fb]))
    if keys:
        print(f"\n| profile fact | {args.a} | {args.b} |\n|---|---|---|")
        for k in keys:
            print(f"| {k} | {fa.get(k, 'n/a')} | {fb.get(k, 'n/a')} |")


if __name__ == "__main__":
    main()
