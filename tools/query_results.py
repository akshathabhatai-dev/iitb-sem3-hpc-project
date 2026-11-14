"""Compact view of a results CSV: per-run rows plus mean and spread across repeats.

    uv run python -m tools.query_results --list                          # this machine's CSVs with row counts
    uv run python -m tools.query_results --suite step1_replay
    uv run python -m tools.query_results --suite stages --config resnet50/ --summary
    uv run python -m tools.query_results --suite stages --cols samples_per_s h2d_ms_mean fwd_ms_mean
    uv run python -m tools.query_results --suite stages --list-cols clock

Configs are identified by config_file (as in analysis.tables: "resnet50/baseline", compositions
"resnet50/baseline + resnet50/stage4a_channels_last[compute]"), because names like s0_synthetic_gpu
repeat across models. --config filters by substring (several = OR). The FIRST column also gets
min / max / cv across repeats in the summary; the others get the mean.
Reads this machine's results/raw/<machine>/ (hpc.machine); --machine <id> reads another machine's.
Every --suite query is also written to results/summary/<machine>/query_<suite>[_<config filter>].md
(the command and the same tables); --list and --list-cols only print.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime

import pandas as pd

from hpc import RESULTS
from hpc.machine import known_machines, machine_id, raw_dir, summary_dir

DEFAULT_COLS = ["samples_per_s", "step_ms_p50", "data_wait_frac", "gpu_span_frac", "achieved_tflops",
                "sm_clock_median", "power_mean_w", "power_limit_mean_w", "temp_max", "cpu_pct_mean"]
TEXT_COLS = ["useful_tokens_per_s", "padded_token_frac"]  # added when the rows have them (BERT)


def short_name(config_file: str) -> str:
    return " + ".join(p.strip().removeprefix("configs/").replace(".toml", "") for p in str(config_file).split("+"))


def write_markdown(machine: str, suite: str, filters: list[str], blocks: list[str]) -> None:
    """results/summary/<machine>/query_<suite>[_<filters>].md: the command, then each printed table."""
    tag = "_".join(re.sub(r"[^A-Za-z0-9_.-]+", "-", f).strip("-") for f in filters)
    out = summary_dir(machine) / (f"query_{suite}_{tag}.md" if tag else f"query_{suite}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = "uv run python -m tools.query_results " + " ".join(sys.argv[1:])
    text = [f"# {suite}" + (f": {', '.join(filters)}" if filters else ""), "",
            f"- machine: `{machine}`", f"- written: {datetime.now():%Y-%m-%d %H:%M}", f"- command: `{cmd}`", ""]
    for b in blocks:
        text += ["```", b.strip("\n"), "```", ""]
    out.write_text("\n".join(text), encoding="utf-8")
    print(f"\nwrote {out.relative_to(RESULTS.parent).as_posix()}", file=sys.stderr)


def list_csvs(machine: str) -> None:
    print(f"machine {machine} (results/raw/{machine}/)")
    for p in sorted(raw_dir(machine).glob("*.csv")):
        n = sum(1 for _ in open(p, encoding="utf-8", errors="replace")) - 1
        print(f"{p.stem:28s} {n:5d} rows")
    others = [m for m in known_machines() if m != machine]
    if others:
        print("other machines (--machine): " + ", ".join(others))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", help="results/raw/<machine>/<suite>.csv")
    ap.add_argument("--machine", default=None, help="another machine's results (default: this machine)")
    ap.add_argument("--config", nargs="*", default=[], help="substring filter on the config name (OR)")
    ap.add_argument("--cols", nargs="*", default=None, help="columns to show instead of the defaults")
    ap.add_argument("--summary", action="store_true", help="only the per-config summary, no per-run rows")
    ap.add_argument("--list", action="store_true", help="list the result CSVs")
    ap.add_argument("--list-cols", nargs="?", const="", default=None, metavar="SUBSTR",
                    help="print the suite's column names (optionally only those containing SUBSTR)")
    args = ap.parse_args()

    machine = args.machine or machine_id()
    if args.list:
        list_csvs(machine)
        return
    if not args.suite:
        ap.error("--suite is required (or --list)")
    path = raw_dir(machine) / f"{args.suite}.csv"
    if not path.exists():
        sys.exit(f"no {path.relative_to(RESULTS.parent).as_posix()}; --list shows what exists")
    df = pd.read_csv(path, low_memory=False)

    if args.list_cols is not None:
        print("\n".join(c for c in df.columns if args.list_cols in c))
        return

    key = "config_file" if "config_file" in df else "config" if "config" in df else None
    if key:
        df["config"] = df[key].map(short_name) if key == "config_file" else df[key].astype(str)
    if args.config:
        if not key:
            sys.exit("this CSV has no config column; drop --config")
        df = df[df["config"].apply(lambda c: any(s in c for s in args.config))]
    if df.empty:
        sys.exit("no rows match")

    if args.cols:
        missing = [c for c in args.cols if c not in df]
        if missing:
            sys.exit(f"unknown columns: {', '.join(missing)} (--list-cols shows them)")
        cols = args.cols
    else:
        cols = [c for c in DEFAULT_COLS if c in df]
        cols += [c for c in TEXT_COLS if c in df and df[c].notna().any()]
        if not cols:  # not a suite CSV (machine_*, max_batch, converge ...): show it whole if narrow
            if len(df.columns) > 14:
                sys.exit("not a suite CSV and too wide to print; pick columns with --cols (see --list-cols)")
            cols = [c for c in df.columns if c != "config"]

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_colwidth", 70)
    fmt = lambda x: f"{x:.4g}"  # noqa: E731

    blocks: list[str] = []

    def emit(text: str) -> None:
        print(text)
        blocks.append(text)

    if "preflight_failures" in df:
        bad = df[df["preflight_failures"].fillna("").astype(str).str.len() > 0]
        if len(bad):
            emit(f"WARNING: {len(bad)} rows ran with pre-flight failures (--force; not valid data): "
                  + ", ".join(sorted(set(bad["config"]))))

    ids = [c for c in ("config", "repeat") if c in df]
    if not args.summary or not key:
        extra = [c for c in ("plateau_reached",) if c in df and c not in cols]
        emit(df[ids + cols + extra].to_string(index=False, float_format=fmt))
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])] if key else []
    if not num:
        write_markdown(machine, args.suite, args.config, blocks)
        return
    g = df.groupby("config", sort=False)
    out = g[num].mean()
    first = num[0]
    out.insert(0, "runs", g.size())
    out.insert(2, f"{first}_min", g[first].min())
    out.insert(3, f"{first}_max", g[first].max())
    out.insert(4, f"{first}_cv", g[first].std() / g[first].mean())
    print()
    emit(f"mean per config ({first}: also min / max / cv across repeats)\n" + out.to_string(float_format=fmt))
    write_markdown(machine, args.suite, args.config, blocks)


if __name__ == "__main__":
    main()
