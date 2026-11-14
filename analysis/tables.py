"""Summarise a benchmark suite: one row per config, median across repeats, and what each change bought.

    uv run python -m analysis.tables                                   # suite "stages"
    uv run python -m analysis.tables --suite final_matrix
    uv run python -m analysis.tables --stage resnet50/stage1a_workers   # one stage vs the one before it

Reads this machine's results/raw/<machine>/<suite>.csv (hpc.machine), so every comparison is between runs of
one machine; --machine <id> reads another machine's. Prints a markdown table and writes it to
results/summary/<machine>/<suite>.md, plus the numbers to results/summary/<machine>/<suite>.csv. Per config:
    vs baseline   median samples/s / that of its model's baseline (default <model>/baseline; --baseline overrides)
    previous      the nearest stage it inherits from that is in the same suite (hpc.config.ancestors)
    step x        median samples/s / that of `previous`: what this one config change bought
--stage prints only that comparison, ASCII-only (tools\\capture.ps1 puts it into notes.md), and writes it to
results/summary/<machine>/<suite>_<model>_<stage>.md (the "wrote" line goes to stderr, so stdout is only the
comparison). A step smaller than twice the larger run-to-run CV is flagged as within noise.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import pandas as pd

from hpc import ROOT
from hpc.machine import known_machines, machine_id, raw_dir, summary_dir
from hpc.config import ancestors, config_hash, load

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


def config_name(config_file: str) -> str:
    """configs/resnet50/stage1a_workers.toml -> resnet50/stage1a_workers (compositions part by part)."""
    return " + ".join(p.strip().removeprefix("configs/").replace(".toml", "") for p in str(config_file).split("+"))


def compute(suite: str, baselines: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(raw_dir() / f"{suite}.csv", low_memory=False)
    # identity = config file (names like s0_synthetic_gpu repeat across models)
    df["config"] = df["config_file"].map(config_name)
    g = df.groupby("config", sort=False)
    out = g[[c for c in COLUMNS if c in df]].median()
    if "useful_tokens_per_s" in df and df["useful_tokens_per_s"].notna().any():
        out["useful_tokens_per_s"] = g["useful_tokens_per_s"].median()
    out.insert(0, "runs", g.size())
    out.insert(1, "plateau", g["plateau_reached"].mean())
    out["thr_min"] = g["samples_per_s"].min()
    out["thr_max"] = g["samples_per_s"].max()
    out["run_cv"] = g["samples_per_s"].std() / g["samples_per_s"].mean()
    if "cpu_core_s_per_sample" in out:
        out["cpu_core_s_per_sample"] *= 1e3
    # config names are "<model folder>/<stage>": a row is compared with the baseline of its own model
    if baselines is None:
        baselines = [f"{m}/baseline" for m in dict.fromkeys(c.split("/", 1)[0] for c in out.index)]
    base = {b.split("/", 1)[0]: out.loc[b, "samples_per_s"] for b in baselines if b in out.index}
    if base:
        out["speedup"] = [r / base[c.split("/", 1)[0]] if c.split("/", 1)[0] in base else float("nan")
                          for c, r in zip(out.index, out["samples_per_s"])]
    prev = [next((a for a in ancestors(c) if a in out.index), None) for c in out.index]
    out["previous"] = prev
    out["step_speedup"] = [out.loc[c, "samples_per_s"] / out.loc[p, "samples_per_s"] if p else float("nan")
                           for c, p in zip(out.index, prev)]
    return out


def summarize(suite: str, baselines: list[str] | None = None) -> pd.DataFrame:
    out = compute(suite, baselines)
    summary_dir().mkdir(parents=True, exist_ok=True)
    out.to_csv(summary_dir() / f"{suite}.csv")
    return out


def within_noise(step: float, cvs: list[float]) -> bool:
    cv = max((c for c in cvs if c == c), default=0.0)
    return abs(step - 1) < 2 * cv


def to_markdown(out: pd.DataFrame) -> str:
    cols = [c for c in COLUMNS if c in out]
    has_prev = out["previous"].notna().any()
    head = ["config", "runs", *[COLUMNS[c][0] for c in cols]]
    head += ["previous", "step x"] if has_prev else []
    head += ["vs baseline"] if "speedup" in out else []
    head += ["run_cv"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, r in out.iterrows():
        cells = [name, f"{int(r['runs'])}"]
        cells += [COLUMNS[c][1].format(r[c]) if pd.notna(r[c]) else "—" for c in cols]
        if has_prev:
            p = r["previous"]
            cells += [p.split("/", 1)[-1] if isinstance(p, str) else "—",
                      f"{r['step_speedup']:.2f}x" if pd.notna(r["step_speedup"]) else "—"]
        if "speedup" in out:
            cells.append(f"{r['speedup']:.2f}x" if pd.notna(r["speedup"]) else "—")
        cells.append(f"{r['run_cv']:.1%}" if pd.notna(r["run_cv"]) else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def same_settings(suite: str, stage: str) -> str | None:
    """The config in the suite whose resolved settings equal `stage`'s (same config_hash), if any."""
    path = ROOT / "configs" / f"{stage}.toml"
    if not path.exists():
        return None
    h = config_hash(load(path))
    df = pd.read_csv(raw_dir() / f"{suite}.csv", usecols=["config_file", "config_hash"])
    hits = df.loc[df["config_hash"] == h, "config_file"]
    return config_name(hits.iloc[0]) if len(hits) else None


def stage_report(suite: str, stage: str) -> str:
    """One stage against the stage before it, ASCII-only markdown (no file written)."""
    path = raw_dir() / f"{suite}.csv"
    if not path.exists():
        others = [m for m in known_machines() if m != machine_id()]
        hint = f" Other machines with results: {', '.join(others)} (--machine)." if others else ""
        return (f"{stage}: not measured on machine {machine_id()} yet "
                f"(no results/raw/{machine_id()}/{suite}.csv; RUNBOOK section 3).{hint}")
    out = compute(suite)
    note = ""
    if stage not in out.index:
        # a pointer config (final.toml) has the settings of a stage in the suite: same config_hash, same runs
        twin = same_settings(suite, stage)
        if not twin:
            return f"{stage}: not measured in suite {suite} on machine {machine_id()} yet (RUNBOOK section 3)."
        note = f"`{stage}` has exactly the settings of `{twin}`: these are its runs."
        stage = twin
    r = out.loc[stage]

    def thr(x, name):
        cv = f"{x['run_cv']:.1%}" if pd.notna(x["run_cv"]) else "n/a"
        s = f"{x['samples_per_s']:.1f} ({int(x['runs'])} runs, cv {cv})"
        if "useful_tokens_per_s" in out and pd.notna(x.get("useful_tokens_per_s")):
            s += f", {x['useful_tokens_per_s']:,.0f} useful tokens/s"
        return f"`{name}` {s}"

    lines = [f"Suite `{suite}` on machine `{machine_id()}`, median samples/s over the repeats "
             "(valid timing, not a profiled run):", ""]
    if note:
        lines += [note, ""]
    lines.append(f"- this stage: {thr(r, stage)}")
    p = r["previous"]
    if isinstance(p, str):
        lines.append(f"- previous:   {thr(out.loc[p], p)}")
        step = r["step_speedup"]
        verdict = "within run-to-run noise (no measurable change)" if within_noise(
            step, [r["run_cv"], out.loc[p, "run_cv"]]) else "measurable"
        lines.append(f"- **step x {step:.2f}** ({(step - 1):+.1%}): {verdict}")
    else:
        older = ancestors(stage)
        lines.append("- previous:   " + (f"none measured yet (`{older[0]}` is not in `{suite}`)" if older
                                       else "none (stage 0)"))
    if "speedup" in out and pd.notna(r.get("speedup")) and not stage.endswith("/baseline"):
        lines.append(f"- vs baseline: x {r['speedup']:.2f}")
    return "\n".join(lines)


def write_markdown(name: str, title: str, body: str) -> None:
    """results/summary/<machine>/<name>.md: the command, then the printed markdown."""
    out = summary_dir() / f"{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = "uv run python -m analysis.tables " + " ".join(sys.argv[1:])
    out.write_text(f"# {title}\n\n- machine: `{machine_id()}`\n- written: {datetime.now():%Y-%m-%d %H:%M}\n"
                   f"- command: `{cmd}`\n\n{body}\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT).as_posix()}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="stages", help="results/raw/<machine>/<suite>.csv (default: stages)")
    ap.add_argument("--machine", default=None, help="another machine's results (default: this machine)")
    ap.add_argument("--baseline", nargs="*", default=None,
                    help="one config per model (default: <model>/baseline for every model in the suite)")
    ap.add_argument("--stage", default=None, help="only this stage vs the one before it, e.g. resnet50/stage1a_workers")
    args = ap.parse_args()
    if args.machine:
        os.environ["HPC_MACHINE"] = args.machine
        machine_id.cache_clear()
    if args.stage:
        stage = args.stage.removeprefix("configs/").removesuffix(".toml")
        report = stage_report(args.suite, stage)
        print(report)
        if (raw_dir() / f"{args.suite}.csv").exists():
            write_markdown(f"{args.suite}_{stage.replace('/', '_')}", f"{stage} vs the stage before it", report)
        return
    table = to_markdown(summarize(args.suite, args.baseline))
    print(table)
    write_markdown(args.suite, f"Suite {args.suite}", table)


if __name__ == "__main__":
    main()
