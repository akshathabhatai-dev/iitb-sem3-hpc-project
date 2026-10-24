"""Summarise a benchmark suite: one row per config, median across repeats.

    uv run python -m analysis.tables --suite final --baseline resnet50/baseline bert/baseline

Prints a markdown table and writes results/summary/<suite>.csv. With --baseline (one config per
model), each row's speedup is relative to the baseline of its own model.
"""

from __future__ import annotations

import argparse

import pandas as pd

from hpc import RESULTS

COLUMNS = {  # source column -> (header, format)
    "samples_per_s": ("samples/s", "{:.1f}"),
    "step_ms_p50": ("step p50 ms", "{:.0f}"),
    "step_ms_p95": ("step p95 ms", "{:.0f}"),
    "data_wait_frac": ("data-wait", "{:.0%}"),
    "gpu_span_frac": ("GPU span", "{:.0%}"),
    "achieved_tflops": ("TFLOPS", "{:.2f}"),
    "pct_of_measured_peak": ("% peak", "{:.0f}"),
    "cpu_core_s_per_sample": ("CPU ms/sample", "{:.1f}"),
    "peak_mem_reserved_mib": ("VRAM MiB", "{:.0f}"),
    "sm_clock_median": ("SM MHz", "{:.0f}"),
    "temp_max": ("max C", "{:.0f}"),
    "throttled_frac": ("throttled", "{:.0%}"),
}


def summarize(suite: str, baselines: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "raw" / f"{suite}.csv")
    # identity = config file (names like s0_synthetic_gpu repeat across models)
    df["config"] = df["config_file"].str.replace("configs/", "", regex=False).str.replace(".toml", "", regex=False)
    g = df.groupby("config", sort=False)
    out = g[[c for c in COLUMNS if c in df]].median()
    out.insert(0, "runs", g.size())
    out.insert(1, "plateau", g["plateau_reached"].mean())
    out["thr_min"] = g["samples_per_s"].min()
    out["thr_max"] = g["samples_per_s"].max()
    out["run_cv"] = g["samples_per_s"].std() / g["samples_per_s"].mean()
    if "cpu_core_s_per_sample" in out:
        out["cpu_core_s_per_sample"] *= 1e3
    # config names are "<model folder>/<stage>": a row is compared with the baseline of its own model
    base = {b.split("/", 1)[0]: out.loc[b, "samples_per_s"] for b in baselines or [] if b in out.index}
    if base:
        out["speedup"] = [r / base[c.split("/", 1)[0]] if c.split("/", 1)[0] in base else float("nan")
                          for c, r in zip(out.index, out["samples_per_s"])]
    (RESULTS / "summary").mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "summary" / f"{suite}.csv")
    return out


def to_markdown(out: pd.DataFrame) -> str:
    cols = [c for c in COLUMNS if c in out]
    extra = [c for c in ("speedup", "run_cv") if c in out]
    head = ["config", "runs", *[COLUMNS[c][0] for c in cols], *extra]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, r in out.iterrows():
        cells = [name, f"{int(r['runs'])}"]
        cells += [COLUMNS[c][1].format(r[c]) if pd.notna(r[c]) else "—" for c in cols]
        cells += ["—" if pd.isna(r[c]) else f"{r['speedup']:.2f}x" if c == "speedup" else f"{r[c]:.1%}"
                  for c in extra]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--baseline", nargs="*", default=None, help="one config per model, e.g. resnet50/baseline")
    args = ap.parse_args()
    print(to_markdown(summarize(args.suite, args.baseline)))


if __name__ == "__main__":
    main()
