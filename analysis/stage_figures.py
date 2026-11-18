"""The data figures of a stage's analysis PDF, drawn the same way for every stage.

    uv run python -m analysis.stage_figures resnet50/stage3a_nosync
    uv run python -m analysis.stage_figures resnet50/stage3b_tf32 --stability-last 5
    uv run python -m analysis.stage_figures bert/stage2a_pretokenized --machine rtx3000-ada-laptop_ultra9-185h

The ladder is the given stage plus every stage it inherits from (hpc.config.ancestors), in ladder order, keeping
those measured in the suite (default `stages`). `previous` is the nearest measured ancestor (the pairing of
`analysis.tables --stage`). Medians, min/max and CVs come from analysis.tables.compute, so figures and summary
tables show the same numbers.

Colours are fixed per stage by its position in the model's ladder (suite `stages` order): baseline blue, 1a
orange, 1b green, 2a purple, 2b amber, 3a pink, ... A stage keeps its colour in every PDF. Hatched bars are a
copy hidden on a side stream, or a cold-cache run. Phases: data wait grey, H2D red, forward blue, backward
purple, optimizer amber, other light grey.

Writes results/figures/<machine>/stages_<model>_<stage>/ (or --out), in PDF reading order:
    01_throughput.png        median samples/s, min-max whiskers, x vs baseline, GPU-only ceiling(s)
    02_step_breakdown.png    per-phase CUDA-event means stacked, label = wall-clock step p50
    03_phase_delta.png       previous vs target per phase + GPU kernel time per library (two latest nsys captures)
    04_h2d_copy.png          nsys: bytes copied host -> GPU per step, copy time per step (hatched = hidden)
    05_profile_counters.png  nsys: GPU busy %, cudaStreamSynchronize per step, kernels per step
    06_cpu.png               CPU core-ms per sample (log) + whole-machine CPU %
    07_gpu_power_clock.png   mean power vs limit, median SM clock, power-throttled share of the window
    08_per_repeat.png        samples/s per repeat + the phase that changed most, per repeat
    09_runs_vs_clock.png     each run's samples/s against its median SM clock
    10_cold_cache.png        warm vs cold-cache samples/s and data-wait share (only stages with *_cold.csv runs)
    11_loader_supply.png     loader-only supply vs workers against GPU demand (ResNet-50)
    12_decode_cost.png       per-image CPU cost of each input-pipeline step (machine_decode.csv)
    13_stability.png         every timed run of the last N stages, cold runs as squares, CV each
    14_variance.png          every run's % from its stage median, all ladder stages, CV each
    15_time_to_accuracy.png  validation accuracy vs training minutes for ladder stages with a converge.csv run
    16_latency.png           step latency p50 / p95 along the ladder + latency vs throughput per stage
    17_batch_scaling.png     latency and throughput vs batch size (max_batch.csv rows matching the target's precision)
    18_cost.png              GPU J per sample, minutes and Wh per epoch (money per epoch with --price-per-hour)
    19_amdahl.png            each change's measured speedup vs Amdahl's prediction from its phase times + curves
    20_amdahl_cpu_threads.png  Amdahl fit of CPU thread scaling (cpu_threads.csv, ResNet-50)
Machine figures (PCIe, thermal, roofline) are not per stage and stay in `analysis.plots machine`.
    figures.md               the numbers behind each figure, for the captions
A figure whose inputs do not exist is skipped with a message. Timing comes only from suites; nsys data is used
as shares, counts, bytes and GPU ms per profiled step, never as a speed.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import plots
from analysis.plots import AXIS, GRID, INK, INK2, MUTED, SLOTS, SURFACE, plt
from analysis.tables import compute, config_name
from hpc import RESULTS
from hpc.config import ancestors
from hpc.machine import machine_dir, machine_id, profiles_dir, raw_dir

plt.rcParams["hatch.linewidth"] = 1.6
HATCH = "///"
# stage colour by ladder position: the first five are the ones the stage 1b-2b PDFs use
PALETTE = [SLOTS[0], SLOTS[1], SLOTS[2], SLOTS[6], SLOTS[3], SLOTS[4], SLOTS[5], SLOTS[7],
           "#0f9ba8", "#9a6a2f", "#5b6b7c", "#b04fc4"]
PHASES = [("data_wait_ms_mean", "Data wait", "#bdbcb4"), ("h2d_ms_mean", "H2D copy on compute stream", SLOTS[7]),
          ("fwd_ms_mean", "Forward", SLOTS[0]), ("bwd_ms_mean", "Backward", SLOTS[6]),
          ("opt_ms_mean", "Optimizer", SLOTS[3])]
OTHER = ("Other", GRID)

DESCRIPTIONS = {
    "resnet50/stage1a_workers": "workers",
    "resnet50/stage1b_prefetch": "prefetch",
    "resnet50/stage2a_uint8_gpu": "uint8 GPU",
    "resnet50/stage2b_shards": "shards",
    "resnet50/stage3a_nosync": "no sync +\ncudnn.benchmark",
    "resnet50/stage3b_tf32": "TF32",
    "resnet50/stage3c_bf16": "BF16",
    "resnet50/stage4a_channels_last": "channels_last",
    "resnet50/stage4b_compile": "torch.compile",
    "resnet50/stage4c_fused_opt": "fused optimizer",
    "bert/stage2a_pretokenized": "pretokenized",
    "bert/stage3a_nosync": "no sync",
    "bert/stage3b_tf32": "TF32",
    "bert/stage3c_bf16": "BF16",
    "bert/stage4a_sdpa": "SDPA",
    "bert/stage4b_compile": "torch.compile",
    "bert/stage4c_fused_opt": "fused optimizer",
    "bert/stage5a_dynamic_pad": "dynamic padding",
    "bert/stage5b_buckets": "length buckets",
}
UNIT = {"resnet50": ("Images", "image"), "bert": ("Sentences", "sentence")}
MODEL_TITLE = {"resnet50": "ResNet-50 on Food-101", "bert": "BERT-base on SST-2"}
# NVTX ranges that cuDNN / cuBLAS emit (nsys --trace cudnn,cublas); first match wins
LIBRARIES = [("cuDNN\nconvolutions", r"^cuDNN:cudnn(BackendExecute|Convolution)"),
             ("cuDNN\nBatchNorm", r"^cuDNN:cudnnBatchNormalization"),
             ("cuBLAS\nGEMMs", r"^cuBLAS:"),
             ("cuDNN\nother", r"^cuDNN:")]
SOURCES = {"files": "per-file full-size JPEG", "shards": "256 px JPEG in tar shards"}
# End-of-ladder demand estimate (docs/HPC-Capstone-Runtime-Estimates.md, RUNBOOK section 2): drawn as a projection
EXPECTED_DEMAND = {"resnet50": 450}


# ------------------------------------------------------------------ names and colours

def short(stage: str) -> str:
    """resnet50/stage3a_nosync -> 3a, resnet50/baseline -> Baseline."""
    m = re.match(r"stage(\d+[a-z]*)_", stage.split("/", 1)[1])
    return m.group(1) if m else stage.split("/", 1)[1].capitalize()


def describe(stage: str) -> str:
    if stage.endswith("/baseline"):
        return ""
    return DESCRIPTIONS.get(stage, stage.split("/", 1)[1].split("_", 1)[-1].replace("_", " "))


def label(stage: str, sep: str = "\n") -> str:
    d = describe(stage)
    if not d:
        return short(stage)
    return f"{short(stage)}{sep}{d if sep == chr(10) else d.replace(chr(10), ' ')}"


def stage_colors(model: str) -> dict[str, str]:
    order = [config_name(c) for c in plots._suite_order("stages") if f"/{model}/" in c]
    return {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(order)}


def fmt_delta(d: float) -> str:
    return f"{round(d, 1) + 0.0:+.1f}"  # + 0.0 turns -0.0 into 0.0


class Ladder:
    """The target stage, the measured stages it inherits from, and their suite rows."""

    def __init__(self, stage: str, suite: str, stability_last: int):
        self.stage, self.suite, self.model = stage, suite, stage.split("/", 1)[0]
        self.summary = compute(suite)
        if stage not in self.summary.index:
            raise SystemExit(f"{stage} is not measured in suite {suite} on machine {machine_id()} "
                             f"(results/raw/{machine_id()}/{suite}.csv).")
        runs = pd.read_csv(raw_dir() / f"{suite}.csv", low_memory=False)
        runs["config"] = runs["config_file"].map(config_name)
        chain = [*reversed(ancestors(stage)), stage]
        self.stages = [s for s in chain if s in self.summary.index]
        self.runs = runs[runs["config"].isin(self.stages)].sort_values("timestamp")
        prev = self.summary.loc[stage, "previous"]
        self.previous = prev if isinstance(prev, str) else None
        self.recent = self.stages[-stability_last:]
        self.price_per_hour: float | None = None  # --price-per-hour, for 18_cost
        self.unit, self.unit1 = UNIT.get(self.model, ("Samples", "sample"))
        palette = stage_colors(self.model)
        self.color = {s: palette.get(s, SLOTS[i % len(SLOTS)]) for i, s in enumerate(self.stages)}

    def colors(self, stages=None) -> list[str]:
        return [self.color[s] for s in (stages or self.stages)]

    def med(self, col: str) -> pd.Series:
        """Median of a per-run column over each stage's repeats, in ladder order."""
        return self.runs.groupby("config")[col].median().reindex(self.stages)

    def setting(self, stage: str, col: str):
        return self.runs.loc[self.runs["config"] == stage, col].iloc[0]


def ceilings_for(L: Ladder) -> list[tuple[str, float]]:
    """GPU-only ceilings (thermal test: one real batch resident on the GPU, sustained) for each precision on
    the ladder that has one in machine/<machine>/ceilings.json (the thermal test runs ResNet-50)."""
    path = machine_dir() / "ceilings.json"
    if not path.exists() or L.model != "resnet50":
        return []
    c = pd.read_json(path, typ="series")
    out = []
    for p in dict.fromkeys(L.runs["compute.precision"].dropna()):
        t = c.get(f"thermal_{p}")
        if isinstance(t, dict) and t.get("last2min_samples_per_s"):
            out.append((p, float(t["last2min_samples_per_s"])))
    return out


def prec_name(p: str) -> str:
    return p.split("_")[0].upper()


def draw_ceilings(ax, caps, x_left: float) -> None:
    for p, v in caps:
        ax.axhline(v, color=INK2, linewidth=1.2, linestyle="--", zorder=1)
        # below the line: the space above it holds the bars' value labels
        ax.annotate(f"GPU-only ceiling\n({prec_name(p)}, {v:.1f})", (x_left, v), xytext=(0, -3),  # fits one column
                    textcoords="offset points", va="top", color=INK2, fontsize=8,
                    bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))


def bars(ax, x, values, colors, labels=None, hatched=None, width=0.6, fontsize=8):
    """Bars in the stage colours, hatched where asked, value labels in ink above each bar."""
    hatched = hatched or [False] * len(values)
    for xi, v, c, h in zip(x, values, colors, hatched):
        ax.bar(xi, v, width=width, color=c, hatch=HATCH if h else None, edgecolor=SURFACE if h else c,
               linewidth=0, zorder=2)
    for xi, v, t in zip(x, values, labels or [None] * len(values)):
        if t is not None and v == v:
            ax.annotate(t, (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        color=INK, fontsize=fontsize)
    ax.grid(axis="x", visible=False)


# ------------------------------------------------------------------ suite figures

def fig_throughput(L: Ladder, out: Path) -> str:
    s = L.summary.loc[L.stages]
    x = np.arange(len(s))
    med = s["samples_per_s"].to_numpy()
    sp = s["speedup"] if "speedup" in s else pd.Series(np.nan, index=s.index)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars(ax, x, med, L.colors(), width=0.6)
    ax.errorbar(x, med, yerr=np.vstack([med - s["thr_min"], s["thr_max"] - med]), fmt="none", ecolor=INK2,
                elinewidth=1.2, capsize=5, zorder=3)
    for xi, v, top, r in zip(x, med, s["thr_max"], sp):
        ax.annotate(f"{v:.1f}\n{r:.2f}x" if r == r else f"{v:.1f}", (xi, top), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=9,
                    bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))
    caps = ceilings_for(L)
    draw_ceilings(ax, caps, -0.45)
    ax.set_xticks(x, [label(c) for c in s.index])
    ax.set_ylim(0, max([*s["thr_max"], *[v for _, v in caps]]) * 1.25)
    n = int(s["runs"].min())
    ax.set_ylabel(f"{L.unit} / s (median of {n} runs)")
    ax.set_title(f"Training throughput, {MODEL_TITLE.get(L.model, L.model)} (whiskers: min-max of {n} runs)",
                 loc="left")
    plots.save(fig, "01_throughput", out)
    rows = [f"| {label(c, ' ')} | {r.samples_per_s:.1f} | {r.thr_min:.1f}-{r.thr_max:.1f} | "
            f"{r.step_speedup:.2f}x | {sp[c]:.2f}x | {r.run_cv:.1%} |" for c, r in s.iterrows()]
    return ("Median throughput per stage, min-max whiskers; label = median and speedup over the baseline."
            + (" Dashed: " + ", ".join(f"{prec_name(p)} GPU-only ceiling {v:.1f}" for p, v in caps)
               + " (ceilings.json)." if caps else "")
            + f"\n\n| stage | {L.unit1}s/s | min-max | step x | vs baseline | run CV |\n|---|---|---|---|---|---|\n"
            + "\n".join(rows).replace("nanx", "-"))


def phase_table(L: Ladder) -> pd.DataFrame:
    ph = pd.DataFrame({name: L.med(k) for k, name, _ in PHASES}).fillna(0)
    ph[OTHER[0]] = (L.med("step_ms_mean") - ph.sum(axis=1)).clip(lower=0)
    return ph


def fig_step_breakdown(L: Ladder, out: Path) -> str:
    ph = phase_table(L)
    p50 = L.med("step_ms_p50")
    colors = [c for _, _, c in PHASES] + [OTHER[1]]
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(ph) + 1.6))
    y = np.arange(len(ph))
    left = np.zeros(len(ph))
    for name, color in zip(ph.columns, colors):
        v = ph[name].to_numpy()
        ax.barh(y, v, left=left, height=0.55, color=color, label=name, edgecolor=SURFACE, linewidth=1.5)
        for yi, lo, w in zip(y, left, v):
            if w > 45:  # label segments wide enough to hold the number
                ax.annotate(f"{w:.0f}", (lo + w / 2, yi), ha="center", va="center", fontsize=8,
                            color="#ffffff" if name not in ("Data wait", "Other") else INK)
        left += v
    for yi, end, wall in zip(y, left, p50):
        ax.annotate(f"{wall:.0f} ms", (end, yi), xytext=(6, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9, fontweight="semibold")
    ax.set_yticks(y, [label(c, " ") for c in ph.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(left.max(), p50.max()) * 1.13)
    ax.set_xlabel("ms per step (per-phase CUDA-event means; label = wall-clock step p50)")
    ax.set_title("Where each step's time goes", loc="left")
    h = ax.get_position().height * fig.get_figheight()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.5 / h), ncol=6, fontsize=8, handlelength=1.4,
              columnspacing=1.0)
    plots.save(fig, "02_step_breakdown", out)
    tab = pd.concat([p50.rename("Step p50 (wall clock)"), L.med("gpu_step_ms_p50").rename("GPU step p50"), ph],
                    axis=1)
    lines = ["| ms per step | " + " | ".join(label(c, " ") for c in tab.index) + " |",
             "|---|" + "---|" * len(tab)]
    lines += [f"| {col} | " + " | ".join(f"{v:.1f}" for v in tab[col]) + " |" for col in tab.columns]
    return ("Mean step time split into phases (median over runs of each run's per-phase mean; Other = mean step "
            "minus the phases).\n\n" + "\n".join(lines))


def fig_cpu(L: Ladder, out: Path) -> str:
    v = L.summary.loc[L.stages, "cpu_core_s_per_sample"]  # core-ms per sample (tables.compute scales it)
    pct = L.med("cpu_pct_mean")
    x = np.arange(len(L.stages))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    bars(a1, x, v.to_numpy(), L.colors(), [f"{t:.3g}" for t in v])
    a1.set_yscale("log")
    a1.set_ylim(10 ** np.floor(np.log10(v.min())), 10 ** (np.log10(v.max()) + 0.35))
    a1.set_ylabel("ms (log scale)")
    a1.set_title(f"CPU core-ms per {L.unit1}", loc="left")
    bars(a2, x, pct.to_numpy(), L.colors(), [f"{t:.0f} %" for t in pct])
    a2.set_ylim(0, pct.max() * 1.2)
    a2.set_ylabel("%")
    a2.set_title("Whole-machine CPU % (timed window)", loc="left")
    for ax in (a1, a2):
        ax.set_xticks(x, [short(c) for c in L.stages], fontsize=8)  # two panels: no room for descriptions
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, "06_cpu", out)
    return ("Left: CPU time of the trainer and its workers over the timed window / samples trained. Right: CPU "
            "utilisation of the whole machine. " + ", ".join(
                f"{label(c, ' ')} {a:.1f} core-ms, {b:.0f} %" for c, a, b in zip(L.stages, v, pct)) + ".")


def fig_power_clock(L: Ladder, out: Path) -> str:
    pw, clk = L.med("power_mean_w"), L.med("sm_clock_median")
    lim, capped = L.med("power_limit_mean_w"), 100 * L.med("power_capped_frac")
    x = np.arange(len(L.stages))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    limit = lim.max() if lim.notna().any() else np.nan
    panels = [(axes[0], pw, "{:.1f}", f"Power (W), cap {limit:.0f} W" if limit == limit else "Power (W)"),
              (axes[1], clk, "{:.0f}", "SM clock (MHz, median)"),
              (axes[2], capped, "{:.0f}", "Power-throttled (%)")]
    for ax, vals, f, title in panels:
        bars(ax, x, vals.to_numpy(), L.colors(), [f.format(t) for t in vals], width=0.65)
        ax.set_xticks(x, [short(c) for c in L.stages], fontsize=8)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylim(0, max(vals.max(), 1) * 1.2)
    if limit == limit:
        axes[0].axhline(limit, color=INK2, linewidth=1.2, linestyle="--")
        axes[0].set_ylim(0, max(pw.max(), limit) * 1.2)
    axes[2].set_ylim(0, 115)
    fig.tight_layout(w_pad=1.5)
    plots.save(fig, "07_gpu_power_clock", out)
    return ("Mean board power (dashed: limit), median SM clock and share of telemetry samples with the GPU "
            "power-capped, timed window: " + ", ".join(
                f"{short(c)} {p:.1f} W / {k:.0f} MHz / {t:.0f} %" for c, p, k, t in zip(L.stages, pw, clk, capped))
            + ".")


def biggest_phase(L: Ladder) -> tuple[str, str]:
    """(column, name) of the phase whose median changed most from previous to target (backward if none)."""
    if not L.previous:
        return "bwd_ms_mean", "Backward"
    d = {(k, n): abs(L.med(k)[L.stage] - L.med(k)[L.previous]) for k, n, _ in PHASES}
    return max(d, key=d.get)


def fig_per_repeat(L: Ladder, out: Path) -> str:
    col, name = biggest_phase(L)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for s in L.recent:
        r = L.runs[L.runs["config"] == s].sort_values("repeat")
        kw = dict(color=L.color[s], marker="o", markersize=4, markeredgecolor=SURFACE, label=label(s, " "))
        a1.plot(r["repeat"], r["samples_per_s"], **kw)
        a2.plot(r["repeat"], r[col], **kw)
    for ax in (a1, a2):
        ax.set_xlabel("repeat")
        ax.set_xticks(sorted(L.runs["repeat"].unique()))
    a1.set_title(f"{L.unit.lower()} / s per repeat", loc="left")
    a2.set_title(f"{name} ms per step, per repeat", loc="left")
    a1.set_ylim(bottom=0)
    a2.set_ylim(bottom=0)
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.1),
               ncol=min(len(L.recent), 4), fontsize=8)
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, "08_per_repeat", out)
    return (f"Each repeat in run order, stages {', '.join(short(s) for s in L.recent)}. Right: {name} (the phase "
            f"that changed most from {short(L.previous) if L.previous else '-'} to {short(L.stage)}).")


def fig_runs_vs_clock(L: Ladder, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for s in L.recent:
        r = L.runs[L.runs["config"] == s]
        ax.scatter(r["sm_clock_median"], r["samples_per_s"], s=40, color=L.color[s], edgecolors=SURFACE,
                   linewidths=1.2, zorder=3, label=label(s, " "))
    ax.set_xlabel("median SM clock in the timed window, MHz")
    ax.set_ylabel(f"{L.unit.lower()} / s, each run")
    ax.set_title("Runs vs SM clock", loc="left")
    ax.legend(loc="best", fontsize=8)
    plots.save(fig, "09_runs_vs_clock", out)
    return ("Each timed run's throughput against its median SM clock: a stage whose points rise with the clock is "
            "GPU-bound; " + ", ".join(
                f"{short(s)} {L.runs.loc[L.runs['config'] == s, 'sm_clock_median'].min():.0f}-"
                f"{L.runs.loc[L.runs['config'] == s, 'sm_clock_median'].max():.0f} MHz" for s in L.recent) + ".")


def cold_runs(stages: list[str]) -> pd.DataFrame:
    frames = []
    for p in sorted(raw_dir().glob("*_cold.csv")):
        d = pd.read_csv(p, low_memory=False)
        d["config"] = d["config_file"].map(config_name)
        d["source"] = p.stem
        frames.append(d[d["config"].isin(stages)])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["config", "samples_per_s"])


def fig_cold(L: Ladder, out: Path) -> str:
    cold = cold_runs(L.stages)
    with_cold = [s for s in L.stages if (cold["config"] == s).any()]
    if not with_cold:
        print("skip 10_cold_cache: no *_cold.csv runs for this ladder")
        return ""
    groups = []  # (stage, warm?, rows)
    for s in with_cold:
        groups += [(s, True, L.runs[L.runs["config"] == s]), (s, False, cold[cold["config"] == s])]
    x = np.arange(len(groups))
    names = [(short(s) if s == L.stages[0] else f"{short(s)} {L.setting(s, 'data.source')}")
             + f"\n{'warm' if w else 'cold'}" for s, w, _ in groups]  # "2a files", "2b shards"
    med = np.array([g["samples_per_s"].median() for _, _, g in groups])
    lo = np.array([g["samples_per_s"].min() for _, _, g in groups])
    hi = np.array([g["samples_per_s"].max() for _, _, g in groups])
    wait = np.array([100 * g["data_wait_frac"].median() for _, _, g in groups])
    cols = [L.color[s] for s, _, _ in groups]
    hatch = [not w for _, w, _ in groups]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    bars(a1, x, med, cols, [f"{m:.1f}\n{len(g)} runs" for m, (_, _, g) in zip(med, groups)], hatch, width=0.7,
         fontsize=7)
    a1.errorbar(x, med, yerr=np.vstack([med - lo, hi - med]), fmt="none", ecolor=INK2, elinewidth=1, capsize=3,
                zorder=3)
    for t in a1.texts:  # labels above the whiskers
        t.xy = (t.xy[0], hi[int(round(t.xy[0]))])
    for p, v in ceilings_for(L):
        a1.axhline(v, color=INK2, linewidth=1.2, linestyle="--", zorder=1)
    a1.set_ylim(0, max(hi.max(), *(v for _, v in ceilings_for(L)), 0) * 1.25)
    a1.set_title(f"{L.unit.lower()} / s (median; whiskers min-max)", loc="left", fontsize=9)
    bars(a2, x, wait, cols, [f"{w:.1f} %" for w in wait], hatch, width=0.7, fontsize=7)
    a2.set_ylim(0, max(wait.max(), 1) * 1.2)
    a2.set_title("Data-wait share of the step", loc="left", fontsize=9)
    for ax in (a1, a2):
        ax.set_xticks(x, names, fontsize=7)
    fig.tight_layout(w_pad=2)
    plots.save(fig, "10_cold_cache", out)
    return ("Warm (solid, stages suite) vs cold cache (hatched; " + ", ".join(sorted(set(cold["source"])))
            + ", RAMMap standby list emptied before each repeat): " + "; ".join(
                f"{short(s)} {'warm' if w else 'cold'} {m:.1f} ({len(g)} runs, data-wait {d:.1f} %)"
                for (s, w, g), m, d in zip(groups, med, wait)) + ".")


def fig_stability(L: Ladder, out: Path) -> str:
    st = L.recent
    cold = cold_runs(st)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    rng = np.random.default_rng(0)  # fixed jitter: the same picture every time
    for i, c in enumerate(st):
        v = L.runs.loc[L.runs["config"] == c, "samples_per_s"].to_numpy()
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(v)), v, s=42, color=L.color[c], edgecolors=SURFACE,
                   linewidths=1.2, zorder=3)
        ax.annotate(f"CV {L.summary.loc[c, 'run_cv']:.1%}", (i, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, -4), textcoords="offset points", ha="center", va="top", color=INK2, fontsize=8)
        cv_ = cold.loc[cold["config"] == c, "samples_per_s"].to_numpy()
        if len(cv_):
            ax.scatter(i + 0.25 + rng.uniform(-0.04, 0.04, len(cv_)), cv_, s=36, marker="s", color=L.color[c],
                       edgecolors=SURFACE, linewidths=1.2, zorder=3)
    allv = [*L.runs.loc[L.runs["config"].isin(st), "samples_per_s"], *cold["samples_per_s"]]
    caps = [(p, v) for p, v in ceilings_for(L) if min(allv) * 0.95 <= v <= max(allv) * 1.05]
    for p, v in caps:
        ax.axhline(v, color=INK2, linewidth=1.2, linestyle="--", zorder=1)
        ax.annotate(f"{prec_name(p)} GPU-only ceiling ({v:.1f})", (len(st) - 0.55, v), xytext=(0, -4),
                    textcoords="offset points", ha="right", va="top", color=INK2, fontsize=8,
                    bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))
    lo, hi = min(allv + [v for _, v in caps]), max(allv + [v for _, v in caps])
    pad = max((hi - lo) * 0.15, hi * 0.01)
    ax.set_ylim(lo - pad, hi + 2.2 * pad)
    ax.set_xlim(-0.5, len(st) - 0.5)
    ax.set_xticks(range(len(st)), [label(c, " ") for c in st], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"{L.unit.lower()} / s, each run")
    ax.set_title(f"Every timed run from stage {short(st[0])} on"
                 + (" (squares: cold cache)" if len(cold) else ""), loc="left")
    plots.save(fig, "13_stability", out)
    return ("Every timed run of " + ", ".join(label(c, " ") for c in st) + "; CV = std/mean over the suite's runs: "
            + ", ".join(f"{short(c)} {L.summary.loc[c, 'run_cv']:.1%}" for c in st)
            + (f". Squares: {len(cold)} cold-cache runs." if len(cold) else "."))


# ------------------------------------------------------------------ nsys figures

def latest_nsys(stage: str) -> Path | None:
    model, stem = stage.split("/", 1)
    caps = sorted((profiles_dir() / stem / model / "nsys").glob("*/nsys_nvtx_sum.csv"))
    return caps[-1].parent if caps else None


def nsys_steps(cap: Path) -> int:
    n = pd.read_csv(cap / "nsys_nvtx_sum.csv")
    return int(n.loc[n["Range"].str.endswith(":step"), "Instances"].iloc[0])


def nsys_metrics(cap: Path) -> dict:
    """Per profiled step: H2D MB and GPU ms, syncs, kernels; GPU busy = kernel time / profiled time."""
    steps = nsys_steps(cap)
    nv = pd.read_csv(cap / "nsys_nvtx_sum.csv")
    prof_ns = nv.loc[nv["Range"].str.endswith(":profiled"), "Total Time (ns)"].iloc[0]
    kern = pd.read_csv(cap / "nsys_cuda_gpu_kern_sum.csv")
    size = pd.read_csv(cap / "nsys_cuda_gpu_mem_size_sum.csv")
    tm = pd.read_csv(cap / "nsys_cuda_gpu_mem_time_sum.csv")
    api = pd.read_csv(cap / "nsys_cuda_api_sum.csv")
    h2d = "[CUDA memcpy Host-to-Device]"
    syncs = api.loc[api["Name"] == "cudaStreamSynchronize", "Num Calls" if "Num Calls" in api else "Count"]
    return {"steps": steps, "capture": cap.name,
            "h2d_mb": size.loc[size["Operation"] == h2d, "Total (MB)"].sum() / steps,
            "h2d_ms": tm.loc[tm["Operation"] == h2d, "Total Time (ns)"].sum() / 1e6 / steps,
            "syncs": syncs.sum() / steps if len(syncs) else 0.0,
            "kernels": kern["Instances"].sum() / steps,
            "busy": 100 * kern["Total Time (ns)"].sum() / prof_ns}


def profiled(L: Ladder) -> dict[str, dict]:
    out = {}
    for s in L.stages:
        cap = latest_nsys(s)
        if cap:
            out[s] = nsys_metrics(cap)
    return out


def fig_h2d(L: Ladder, out: Path) -> str:
    m = profiled(L)
    if not m:
        print("skip 04_h2d_copy: no nsys captures")
        return ""
    st = list(m)
    x = np.arange(len(st))
    hidden = [str(L.setting(s, "data.prefetcher")) != "none" for s in st]
    mb = [m[s]["h2d_mb"] for s in st]
    ms = [m[s]["h2d_ms"] for s in st]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    bars(a1, x, mb, [L.color[s] for s in st], [f"{v:.1f} MB" for v in mb], width=0.65)
    bars(a2, x, ms, [L.color[s] for s in st],
         [f"{v:.1f} ms\n({'hidden' if h else 'blocks GPU'})" for v, h in zip(ms, hidden)], hidden, width=0.65,
         fontsize=7)
    a1.set_ylim(0, max(mb) * 1.25)
    a2.set_ylim(0, max(ms) * 1.3)
    a1.set_title("Bytes copied host → GPU per step", loc="left")
    a2.set_title("Copy time per step (nsys)", loc="left")
    for ax in (a1, a2):
        ax.set_xticks(x, [label(s) for s in st], fontsize=7 if len(st) > 5 else 8)
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, "04_h2d_copy", out)
    missing = [short(s) for s in L.stages if s not in m]
    return ("Host-to-device copies per profiled step (nsys_cuda_gpu_mem_size_sum / _time_sum, latest capture per "
            "stage). Hatched = side-stream prefetcher, the copy overlaps compute: " + ", ".join(
                f"{short(s)} {a:.1f} MB in {b:.1f} ms ({m[s]['capture']})" for s, a, b in zip(st, mb, ms)) + "."
            + (f" No capture: {', '.join(missing)}." if missing else ""))


def fig_counters(L: Ladder, out: Path) -> str:
    m = profiled(L)
    if not m:
        print("skip 05_profile_counters: no nsys captures")
        return ""
    st = list(m)
    x = np.arange(len(st))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for ax, key, f, title in ((axes[0], "busy", "{:.1f}", "GPU busy (%)"),
                              (axes[1], "syncs", "{:.0f}", "Syncs / step"),
                              (axes[2], "kernels", "{:.0f}", "Kernels / step")):
        vals = [m[s][key] for s in st]
        bars(ax, x, vals, [L.color[s] for s in st], [f.format(v) for v in vals], width=0.65)
        ax.set_ylim(0, max(max(vals), 1) * 1.2)
        ax.set_xticks(x, [short(s) for s in st], fontsize=8)
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].set_ylim(0, 115)
    fig.tight_layout(w_pad=1.5)
    plots.save(fig, "05_profile_counters", out)
    return ("From each stage's latest nsys capture (20 profiled steps; shares and counts only): GPU busy = kernel "
            "time / profiled time; cudaStreamSynchronize calls per step; kernel launches per step. " + ", ".join(
                f"{short(s)} {m[s]['busy']:.1f} % / {m[s]['syncs']:.0f} / {m[s]['kernels']:.0f}" for s in st) + ".")


def library_ms(cap: Path) -> pd.Series:
    """GPU ms per profiled step in each library group, from the NVTX ranges projected onto the GPU."""
    proj = pd.read_csv(cap / "nsys_nvtx_gpu_proj_sum.csv")
    steps = nsys_steps(cap)
    out = dict.fromkeys((n for n, _ in LIBRARIES), 0.0)
    for _, r in proj.iterrows():
        for name, pat in LIBRARIES:
            if re.match(pat, str(r["Range"])):
                out[name] += r["Total Proj Time (ns)"] / 1e6 / steps
                break
    return pd.Series(out)


def _paired_bars(ax, cats, before, after, colors):
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2 - 0.02, before, width=w, color=colors[0], zorder=2)
    ax.bar(x + w / 2 + 0.02, after, width=w, color=colors[1], zorder=2)
    for xi, b, a in zip(x, before, after):
        ax.annotate(fmt_delta(a - b), (xi + w / 2 + 0.02, a), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(x, cats, fontsize=8 if len(cats) > 3 else None)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(max(before), max(after)) * 1.15)


def fig_phase_delta(L: Ladder, out: Path) -> str:
    if not L.previous:
        print("skip 03_phase_delta: no measured previous stage")
        return ""
    a, b = L.previous, L.stage
    ph = phase_table(L).loc[[a, b]].drop(columns=OTHER[0])
    ph = ph.loc[:, (ph.max() > 1.0) | ph.columns.isin(["Forward", "Backward", "Optimizer"])]
    caps = [latest_nsys(a), latest_nsys(b)]
    have_prof = all(caps)
    fig, axes = plt.subplots(1, 2 if have_prof else 1, figsize=(7.2 if have_prof else 4.6, 3.0), squeeze=False)
    colors = [L.color[a], L.color[b]]
    wrap = {"Data wait": "Data\nwait", "H2D copy on compute stream": "H2D on\ncompute\nstream"}
    _paired_bars(axes[0, 0], [wrap.get(c, c) for c in ph.columns], ph.loc[a].to_numpy(), ph.loc[b].to_numpy(),
                 colors)
    axes[0, 0].set_ylabel("ms per step (timed suite, mean)")
    axes[0, 0].set_title("Phase time (stages suite)", loc="left")
    text = (f"Phase times from the timed suite, {label(a, ' ')} vs {label(b, ' ')}: " + ", ".join(
        f"{c} {ph.loc[a, c]:.1f} -> {ph.loc[b, c]:.1f} ms ({fmt_delta(ph.loc[b, c] - ph.loc[a, c])})"
        for c in ph.columns) + ".")
    if have_prof:
        lib = pd.DataFrame({a: library_ms(caps[0]), b: library_ms(caps[1])})
        lib = lib[(lib > 0.5).any(axis=1)]
        _paired_bars(axes[0, 1], list(lib.index), lib[a].to_numpy(), lib[b].to_numpy(), colors)
        axes[0, 1].set_ylabel("GPU ms per step (nsys)")
        axes[0, 1].set_title("Kernel time by library (profile)", loc="left")
        text += (f" Right: GPU time per profiled step in cuDNN/cuBLAS ranges (nsys_nvtx_gpu_proj_sum.csv, captures "
                 f"{caps[0].name} and {caps[1].name}): " + ", ".join(
                     f"{n.replace(chr(10), ' ')} {lib.loc[n, a]:.1f} -> {lib.loc[n, b]:.1f} ms" for n in lib.index)
                 + ".")
    else:
        print(f"note 03_phase_delta: no nsys capture for {a if not caps[0] else b}, library panel left out")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, [label(a, " "), label(b, " ")], loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2,
               fontsize=8)
    fig.tight_layout(w_pad=3)
    plots.save(fig, "03_phase_delta", out)
    return text


# ------------------------------------------------------------------ input pipeline and machine figures

def fig_supply(L: Ladder, out: Path) -> str:
    sup = pd.read_csv(raw_dir() / "loader_supply.csv")
    sup["config"] = sup["config_file"].map(config_name)
    pipes = list(dict.fromkeys(sup["config"]))
    users: dict[str, list[str]] = {}  # each stage is fed by the nearest loader_supply config among itself + ancestors
    for s in L.stages:
        feed = next((c for c in [s, *ancestors(s)] if c in pipes), None)
        if feed:
            users.setdefault(feed, []).append(short(s).lower())
    if not users:
        print("skip 11_loader_supply: no loader_supply rows for this ladder")
        return ""
    nw = int(L.setting(L.stage, "data.num_workers"))
    since = next(s for s in L.stages if int(L.setting(s, "data.num_workers")) == nw)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    at_nw = {}
    for feed in [p for p in pipes if p in users]:
        color = L.color.get(feed, SLOTS[0])  # the colour of the stage that introduced this pipeline
        g = sup[sup["config"] == feed].groupby("num_workers", as_index=False)["images_per_s"].median()
        dtype = "uint8" if "uint8" in str(L.setting(feed, "data.transfer")) else "float32"
        src = L.setting(feed, "data.source")
        u = users[feed]
        ax.plot(g["num_workers"], g["images_per_s"], "o-", color=color, markeredgecolor=SURFACE,
                markeredgewidth=1.2, zorder=3,
                label=f"{SOURCES.get(src, src)}, {dtype} ({u[0]}{' ... ' + u[-1] if len(u) > 1 else ''})")
        hit = g.loc[g["num_workers"] == nw, "images_per_s"]
        if len(hit):
            at_nw[feed] = hit.iloc[0]
            ax.annotate(f"{hit.iloc[0]:.0f}", (nw, hit.iloc[0]), xytext=(-6, 6), textcoords="offset points",
                        ha="right", va="bottom", color=color, fontsize=8, fontweight="semibold")
    ax.axvline(nw, color=AXIS, linewidth=1.2, zorder=1)
    ax.annotate(f"{nw} workers (stage {short(since)})", (nw, 0.80), xycoords=("data", "axes fraction"),
                xytext=(4, 0), textcoords="offset points", va="top", color=MUTED, fontsize=8)
    xmax = sup["num_workers"].max()
    ax.set_xticks(sorted(sup["num_workers"].unique()))
    lines = []
    if L.model in EXPECTED_DEMAND:
        lines.append((EXPECTED_DEMAND[L.model],
                      f"expected demand at the end of the ladder: ~{EXPECTED_DEMAND[L.model]} {L.unit.lower()}/s"))
    v = L.summary.loc[L.stage, "samples_per_s"]
    lines.append((v, f"GPU demand at {short(L.stage)} ({prec_name(str(L.setting(L.stage, 'compute.precision')))}): "
                     f"{v:.0f} {L.unit.lower()}/s"))
    for val, text in lines:
        ax.axhline(val, color=MUTED, linewidth=1.2, linestyle="--", zorder=2)
        ax.annotate(text, (xmax + 0.4, val), xytext=(0, 2), textcoords="offset points", ha="right",
                    va="bottom", color=MUTED, fontsize=8)
    ax.set_xlim(-0.8, xmax + 0.6)
    top = sup.loc[sup["config"].isin(users), "images_per_s"].max()  # only the pipelines drawn
    ax.set_ylim(0, max(top, *(val for val, _ in lines)) * 1.3)
    ax.set_xlabel("DataLoader worker processes")
    ax.set_ylabel(f"{L.unit.lower()} / s delivered (no GPU work)")
    ax.set_title("Input-pipeline supply vs GPU demand", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    plots.save(fig, "11_loader_supply", out)
    return ("Loader-only supply against workers (loader_supply.csv). Dashed: " + "; ".join(t for _, t in lines)
            + f". At {nw} workers: " + ", ".join(f"{c.split('/', 1)[1]} {val:.0f}" for c, val in at_nw.items())
            + f" {L.unit1}s/s.")


def fig_variance(L: Ladder, out: Path) -> str:
    """Run-to-run spread of every ladder stage on one scale: each repeat's % from its stage's median."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    rng = np.random.default_rng(0)
    worst = 0.0
    for i, s in enumerate(L.stages):
        v = L.runs.loc[L.runs["config"] == s, "samples_per_s"]
        rel = 100 * (v / v.median() - 1)
        worst = max(worst, rel.abs().max())
        ax.scatter(i + rng.uniform(-0.1, 0.1, len(rel)), rel, s=42, color=L.color[s], edgecolors=SURFACE,
                   linewidths=1.2, zorder=3)
        ax.annotate(f"CV {L.summary.loc[s, 'run_cv']:.1%}", (i, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, -4), textcoords="offset points", ha="center", va="top", color=INK2, fontsize=8)
    ax.axhline(0, color=AXIS, linewidth=1.2, zorder=1)
    lim = max(worst * 1.35, 0.5)
    ax.set_ylim(-lim, lim * 1.25)
    ax.set_xlim(-0.5, len(L.stages) - 0.5)
    ax.set_xticks(range(len(L.stages)), [label(s) for s in L.stages], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("% from the stage's median")
    ax.set_title(f"Repeat-to-repeat variation ({int(L.summary.loc[L.stages, 'runs'].min())} runs per stage)",
                 loc="left")
    plots.save(fig, "14_variance", out)
    return ("Each timed run's samples/s as % from its stage's median (stages suite); CV = std/mean: " + ", ".join(
        f"{short(s)} {L.summary.loc[s, 'run_cv']:.1%}" for s in L.stages)
        + ". analysis.tables flags a step x within twice the larger CV as noise.")


def fig_time_to_accuracy(L: Ladder, out: Path) -> str:
    """Validation accuracy against training time for every ladder stage with a convergence run.
    converge.csv records the config by name (its hash includes the seed), so stages are matched by model + name."""
    conv = pd.read_csv(raw_dir() / "converge.csv")
    conv = conv[conv["model"] == L.model]
    have = [s for s in L.stages if (conv["config"] == s.split("/", 1)[1]).any()]
    if not have:
        print("skip 15_time_to_accuracy: no convergence run for any stage of this ladder")
        return ""
    missing = [short(s) for s in L.stages if s not in have]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    lines = []
    for s in have:
        g = conv[conv["config"] == s.split("/", 1)[1]]
        for k, (run_id, r) in enumerate(g.groupby("run_id", sort=False)):
            curve = r[r["val_set"] != "full"].sort_values("epoch")  # per-epoch eval on the fixed subset
            full = r[r["val_set"] == "full"]
            # The full-test value goes in the legend, not next to the star: the stars bunch up near the end.
            ax.plot(curve["train_s_cum"] / 60, 100 * curve["val_acc"], "o-", color=L.color[s],
                    markeredgecolor=SURFACE, alpha=1 if k == 0 else 0.6,
                    label=f"{label(s, ' ')} (seed {r['seed'].iloc[0]})"
                          + (f": {100 * full.iloc[-1]['val_acc']:.1f} % full test" if len(full) else ""))
            if len(full):
                f = full.iloc[-1]
                ax.scatter([f["train_s_cum"] / 60], [100 * f["val_acc"]], marker="*", s=140, color=L.color[s],
                           edgecolors=INK, linewidths=0.6, zorder=4)
            last = curve.iloc[-1]
            lines.append(f"{label(s, ' ')} seed {r['seed'].iloc[0]}: {100 * last['val_acc']:.1f} % (subset) after "
                         f"{int(last['epoch'])} epochs, {last['train_s_cum'] / 60:.0f} min of training"
                         + (f", full test {100 * full.iloc[-1]['val_acc']:.2f} %" if len(full) else ""))
    ax.set_xlim(left=0)
    ax.set_xlabel("Training time (minutes, excluding evaluation)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Time to accuracy" + (f" (no convergence run yet: {', '.join(missing)})" if missing else ""),
                 loc="left")
    ax.legend(loc="lower right", fontsize=8)
    plots.save(fig, "15_time_to_accuracy", out)
    return ("Accuracy on the fixed eval subset after each epoch against cumulative training time (converge.csv); "
            "star = full test set at the end. " + "; ".join(lines) + "."
            + (f" Not run to convergence yet: {', '.join(missing)}." if missing else ""))


# ------------------------------------------------------------------ latency, batch scaling, cost, Amdahl

def fig_latency(L: Ladder, out: Path) -> str:
    """Step latency (p50, p95) along the ladder, and each stage's operating point latency vs throughput."""
    p50, p95 = L.med("step_ms_p50"), L.med("step_ms_p95")
    thr = L.summary.loc[L.stages, "samples_per_s"]
    batch = L.med("run.batch_size")
    x = np.arange(len(L.stages))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    a1.plot(x, p50, color=INK2, linewidth=1.2, zorder=2)
    a1.plot(x, p95, color=MUTED, linewidth=1.2, linestyle="--", zorder=2, label="p95")
    a1.scatter(x, p50, s=46, color=L.colors(), edgecolors=SURFACE, linewidths=1.2, zorder=3)
    for xi, v in zip(x, p50):
        a1.annotate(f"{v:.0f}", (xi, v), xytext=(0, -12), textcoords="offset points", ha="center", va="top",
                    color=INK, fontsize=8)
    a1.set_xticks(x, [short(s) for s in L.stages], fontsize=8)
    a1.set_ylim(0, max(p95.max(), p50.max()) * 1.12)
    a1.set_ylabel("ms per training step")
    a1.set_title("Step latency (dots p50, dashed p95)", loc="left", fontsize=9)
    a2.plot(thr, p50, color=AXIS, linewidth=1.2, zorder=2)
    a2.scatter(thr, p50, s=46, color=L.colors(), edgecolors=SURFACE, linewidths=1.2, zorder=3)
    groups: list[list[str]] = []  # stages on (nearly) the same point share one label
    for s in L.stages:
        if groups and abs(thr[s] / thr[groups[-1][0]] - 1) < 0.02 and abs(p50[s] / p50[groups[-1][0]] - 1) < 0.02:
            groups[-1].append(s)
        else:
            groups.append([s])
    for i, g in enumerate(groups):
        t, v = thr[g[0]], p50[g[0]]
        a2.annotate("/".join(short(s) for s in g), (t, v), xytext=(6, 2) if i % 2 == 0 else (-6, -4),
                    textcoords="offset points",
                    ha="left" if i % 2 == 0 else "right", va="bottom" if i % 2 == 0 else "top", color=INK2,
                    fontsize=8)
    a2.set_xlim(0, thr.max() * 1.15)
    a2.set_ylim(0, p50.max() * 1.12)
    a2.set_xlabel(f"{L.unit.lower()} / s (median)")
    a2.set_ylabel("step p50, ms")
    a2.set_title("Latency vs throughput", loc="left", fontsize=9)
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, "16_latency", out)
    rows = [f"| {label(s, ' ')} | {int(b)} | {a:.1f} | {c:.1f} | {a / b:.2f} | {t:.1f} |"
            for s, b, a, c, t in zip(L.stages, batch, p50, p95, thr)]
    return ("Wall-clock time per training step (stages suite, median over runs of each run's p50 / p95), and each "
            "stage as a point of latency against throughput. Every stage trains the same batch, so lower step "
            "latency is higher throughput; ms per sample = step p50 / batch.\n\n"
            f"| stage | batch | step p50 ms | step p95 ms | ms per {L.unit1} | {L.unit1}s/s |\n"
            "|---|---|---|---|---|---|\n" + "\n".join(rows))


def fig_batch_scaling(L: Ladder, out: Path) -> str:
    """Latency and throughput against batch size, from tools.max_batch rows with the target's model and precision."""
    mb = pd.read_csv(raw_dir() / "max_batch.csv")
    prec = str(L.setting(L.stage, "compute.precision"))
    cl = bool(L.setting(L.stage, "compute.channels_last"))
    mb = mb[(mb["model"] == L.model) & (mb["precision"] == prec) & (mb["channels_last"].astype(bool) == cl)
            & mb["ok"].astype(bool)]
    if mb.empty:
        print(f"skip 17_batch_scaling: no max_batch rows for {L.model} {prec} channels_last={cl}")
        return ""
    g = mb.groupby("batch_size")["step_ms"].median().sort_index()
    thr = 1000 * g.index.to_numpy() / g.to_numpy()
    b0 = int(L.setting(L.stage, "run.batch_size"))
    gpu0 = L.med("gpu_step_ms_p50")[L.stage]
    wall0, sps0 = L.med("step_ms_p50")[L.stage], L.summary.loc[L.stage, "samples_per_s"]
    c = L.color[L.stage]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    a1.plot(g.index, g.to_numpy(), "o-", color=c, markeredgecolor=SURFACE, zorder=3)
    a2.plot(g.index, thr, "o-", color=c, markeredgecolor=SURFACE, zorder=3, label="GPU-resident batch (max_batch)")
    a1.scatter([b0], [wall0], marker="D", s=46, color=INK, zorder=4)
    a2.scatter([b0], [sps0], marker="D", s=46, color=INK, zorder=4, label=f"{short(L.stage)} timed suite")
    for xi, v in zip(g.index, thr):
        a2.annotate(f"{v:.0f}", (xi, v), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    color=INK, fontsize=7)
    for ax in (a1, a2):
        ax.set_xlabel("batch size")
        ax.set_xticks(g.index)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_ylim(bottom=0)
    a2.set_ylim(0, max(thr.max(), sps0) * 1.2)
    a1.set_ylabel("ms per step")
    a2.set_ylabel(f"{L.unit.lower()} / s")
    a1.set_title("Latency vs batch", loc="left", fontsize=9)
    a2.set_title("Throughput vs batch", loc="left", fontsize=9)
    a2.legend(loc="lower right", fontsize=7)
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, "17_batch_scaling", out)
    sha = ", ".join(sorted(set(mb["git_sha"].astype(str))))
    return (f"tools.max_batch rows ({L.model}, {prec_name(prec)}, channels_last={cl}, git {sha}; median per batch "
            f"of {mb.groupby('batch_size').size().max()} sweeps): one synthetic batch resident on the GPU, so no "
            f"input pipeline and no clock plateau protocol; a scaling shape, not a suite speed. Diamond: "
            f"{short(L.stage)} in the timed suite at batch {b0}, wall p50 {wall0:.1f} ms (GPU step p50 "
            f"{gpu0:.1f} ms), {sps0:.1f} {L.unit1}s/s. "
            + ", ".join(f"batch {b}: {ms:.1f} ms, {t:.0f}/s" for b, ms, t in zip(g.index, g.to_numpy(), thr)) + ".")


# Training-split sizes: Food-101 train 75,750 images; GLUE SST-2 train 67,349 sentences
TRAIN_SET = {"resnet50": 75_750, "bert": 67_349}


def tick(stage: str) -> str:
    return "Base" if stage.endswith("/baseline") else short(stage)


def fig_cost(L: Ladder, out: Path) -> str:
    """GPU energy per sample and time + energy per epoch; with --price-per-hour, money per epoch."""
    thr = L.summary.loc[L.stages, "samples_per_s"]
    pw = L.med("power_mean_w")
    n = TRAIN_SET.get(L.model)
    j = pw / thr  # W / (samples/s) = J per sample
    panels = [(j, "{:.3f}", f"GPU energy per {L.unit1} (J)")]
    if n:
        minutes = n / thr / 60
        wh = j * n / 3600
        panels += [(minutes, "{:.1f}", "Time per epoch (min)"), (wh, "{:.1f}", "GPU energy per epoch (Wh)")]
        if L.price_per_hour:
            money = minutes / 60 * L.price_per_hour
            panels[1] = (money, "{:.3f}", f"Cost per epoch at {L.price_per_hour:g}/GPU-h")
    x = np.arange(len(L.stages))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 2.9), squeeze=False)
    for ax, (vals, f, title) in zip(axes[0], panels):
        bars(ax, x, vals.to_numpy(), L.colors(), [f.format(v) for v in vals], width=0.65, fontsize=7)
        ax.set_ylim(0, vals.max() * 1.2)
        ax.set_xticks(x, [tick(s) for s in L.stages], fontsize=7)
        ax.set_title(title, loc="left", fontsize=9)
    fig.tight_layout(w_pad=1.5)
    plots.save(fig, "18_cost", out)
    base = L.stages[0]
    head = f"| stage | power W | {L.unit1}s/s | J per {L.unit1} | x less energy vs {short(base)} |"
    rows = [f"| {label(s, ' ')} | {pw[s]:.1f} | {thr[s]:.1f} | {j[s]:.3f} | {j[base] / j[s]:.2f}x |"
            for s in L.stages]
    if n:
        head += " min per epoch | Wh per epoch |" + (" cost per epoch |" if L.price_per_hour else "")
        rows = [r + f" {minutes[s]:.1f} | {wh[s]:.1f} |"
                + (f" {minutes[s] / 60 * L.price_per_hour:.3f} |" if L.price_per_hour else "")
                for r, s in zip(rows, L.stages)]
    return ("Cost of training per stage. Energy = mean GPU board power (NVML, timed window) / samples per second; "
            "GPU only: CPU, RAM and the rest of the laptop are not metered. "
            + (f"An epoch is the {L.model} training split, {n:,} {L.unit1}s, at the median suite throughput "
               "(no evaluation, no first-step compile). " if n else "")
            + (f"Money = GPU-hours x {L.price_per_hour:g} (--price-per-hour). " if L.price_per_hour else "")
            + "\n\n" + head + "\n" + "|---" * (head.count("|") - 1) + "|\n" + "\n".join(rows))


AMDAHL_FLOOR = 0.01  # a phase counts as changed when it moved by more than 1 % of the old step


def amdahl(old: pd.Series, new: pd.Series) -> dict:
    """Amdahl's law for one change: p = share of the old step in the phases that got faster (by more than
    AMDAHL_FLOOR of the old step), s = their local speedup; predicted = 1 / ((1 - p) + p / s), limit = 1 / (1 - p)
    (those phases taking no time at all)."""
    imp = (old - new) > AMDAHL_FLOOR * old.sum()
    p = old[imp].sum() / old.sum()
    if not imp.any():  # nothing moved beyond the noise floor
        s = 1.0
    else:
        s = old[imp].sum() / new[imp].sum() if new[imp].sum() > 0 else np.inf
    return {"phases": [c for c in old.index if imp[c]], "p": p, "s": s,
            "pred": 1 / ((1 - p) + p / s), "limit": 1 / (1 - p) if p < 1 else np.inf,
            "slower_ms": (new - old)[(new - old) > AMDAHL_FLOOR * old.sum()].sum()}


def fig_amdahl(L: Ladder, out: Path) -> str:
    """Per ladder step: measured speedup vs the Amdahl prediction from its phase times; Amdahl curves for the
    target's change and for what is left (the target's GPU compute share)."""
    if len(L.stages) < 2:
        print("skip 19_amdahl: needs a measured previous stage")
        return ""
    ph = phase_table(L)
    thr = L.summary.loc[L.stages, "samples_per_s"]
    pairs = list(zip(L.stages[:-1], L.stages[1:]))
    A = {b: {**amdahl(ph.loc[a], ph.loc[b]), "meas": thr[b] / thr[a], "prev": a} for a, b in pairs}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(pairs))
    meas = [A[b]["meas"] for _, b in pairs]
    pred = [A[b]["pred"] for _, b in pairs]
    lim = [A[b]["limit"] for _, b in pairs]
    bars(a1, x, meas, [L.color[b] for _, b in pairs], width=0.6)
    a1.scatter(x, pred, marker="_", s=260, linewidths=2.2, color=INK, zorder=4, label="Amdahl prediction")
    for xi, m, pr, li in zip(x, meas, pred, lim):
        cap = "" if li <= 1.0001 or li > 1e3 else f"\nmax {li:.2f}x" if li < 10 else f"\nmax {li:.0f}x"
        a1.annotate(f"{m:.2f}x{cap}", (xi, max(m, pr)), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=7)
    top = max(*meas, *pred) * 1.35
    a1.axhline(1, color=AXIS, linewidth=1, zorder=1)
    a1.set_ylim(0, top)
    a1.set_xticks(x, [f"{tick(a)}→\n{short(b)}" for a, b in pairs], fontsize=7)
    a1.set_ylabel("speedup over the previous stage")
    a1.set_title("Each change: measured vs Amdahl", loc="left", fontsize=9)
    a1.legend(loc="upper left", fontsize=7)
    t = A[L.stage]
    smax = max(4.0, 2.5 * t["s"]) if np.isfinite(t["s"]) else 4.0
    sgrid = np.linspace(1, smax, 200)
    a2.plot(sgrid, 1 / ((1 - t["p"]) + t["p"] / sgrid), color=L.color[L.stage],
            label=f"{short(L.stage)}'s change, p = {t['p']:.3f}")
    a2.scatter([t["s"]], [t["meas"]], marker="D", s=40, color=INK, zorder=4, label="measured")
    tgt = ph.loc[L.stage]
    pc = tgt[["Forward", "Backward", "Optimizer"]].sum() / tgt.sum()
    a2.plot(sgrid, 1 / ((1 - pc) + pc / sgrid), color=MUTED, linestyle="--",
            label=f"next: GPU compute of {short(L.stage)}, p = {pc:.3f}")
    a2.plot(sgrid, sgrid, color=AXIS, linewidth=1, zorder=1)
    a2.annotate("p = 1 (linear)", (smax, smax), xytext=(-4, -10), textcoords="offset points", ha="right",
                color=MUTED, fontsize=7)
    a2.set_xlim(1, smax)
    a2.set_ylim(1, smax * 1.05)
    a2.set_xlabel("speedup s of the part that is improved")
    a2.set_ylabel("overall speedup")
    a2.set_title("Amdahl's law: S = 1 / ((1-p) + p/s)", loc="left", fontsize=9)
    a2.legend(loc="upper left", fontsize=7)
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, "19_amdahl", out)
    rows = [f"| {short(r['prev'])} → {short(b)} | {', '.join(r['phases']) or '-'} | {r['p']:.3f} | {r['s']:.2f}x | "
            f"{r['pred']:.3f}x | {r['meas']:.3f}x | {r['limit']:.2f}x | {r['slower_ms']:+.1f} |"
            for b, r in A.items()]
    return ("Amdahl's law per change, from the per-phase step times of figure 02 (Other included, so the phases "
            "add up to the mean step): p = share of the previous stage's step in the phases that got faster by more "
            f"than {AMDAHL_FLOOR:.0%} of that step (smaller moves are noise), s = "
            "how much faster they got, prediction 1/((1-p)+p/s), limit 1/(1-p) = those phases costing nothing. "
            "Measured = ratio of median samples/s. Measured below the prediction = phases that got slower "
            "(last column, ms per step) or wall-clock vs CUDA-event differences. Right: the target's change as a "
            f"curve over s; dashed: if only {short(L.stage)}'s GPU compute (forward + backward + optimizer, "
            f"p = {pc:.3f}) got faster, the whole step could gain at most {1 / (1 - pc):.1f}x.\n\n"
            "| change | phases that got faster | p | s | predicted | measured | limit | slower phases ms |\n"
            "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))


MARGIN_RULE = 3.0  # RUNBOOK §2.1: supply must cover the GPU demand of every stage it feeds with >= ~3x margin
PIPELINES = {"resnet50/baseline": "JPEG files, float", "resnet50/stage2a_uint8_gpu": "JPEG files, uint8",
             "resnet50/stage2b_shards": "shards, uint8"}


def fig_worker_choice(L: Ladder, out: Path) -> str:
    """Why stage 1a has the worker count it has: supply / demand margin, parallel efficiency, gain per added
    worker and CPU cost against workers, for every loader_supply pipeline, chosen count marked."""
    sup = pd.read_csv(raw_dir() / "loader_supply.csv")
    sup["config"] = sup["config_file"].map(config_name)
    sup = sup[sup["config"].str.startswith(f"{L.model}/")]
    if sup.empty:
        print("skip 21_worker_choice: no loader_supply rows for this model")
        return ""
    pipes = list(dict.fromkeys(sup["config"]))
    # GPU demand per pipeline: the fastest measured stage (whole suite) that this pipeline feeds
    fed: dict[str, list[str]] = {}
    for s in L.summary.index:
        if s.startswith(f"{L.model}/"):
            feed = next((c for c in [s, *ancestors(s)] if c in pipes), None)
            if feed:
                fed.setdefault(feed, []).append(s)
    demand = {p: L.summary.loc[fed[p], "samples_per_s"].max() for p in pipes if p in fed}
    last = pipes[-1]  # the pipeline the rest of the ladder runs on: also judged against the end-of-ladder estimate
    projected = EXPECTED_DEMAND.get(L.model)
    nw = int(L.setting(L.stage, "data.num_workers"))
    if nw == 0:
        print("skip 21_worker_choice: this ladder has no DataLoader workers yet")
        return ""
    pal = stage_colors(L.model)
    color = {p: pal.get(p, SLOTS[i]) for i, p in enumerate(pipes)}
    name = {p: f"{PIPELINES.get(p, short(p))} ({tick(p)})" for p in pipes}

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    (a1, a2), (a3, a4) = axes
    rows, verdict = [], {}
    for p in pipes:
        g = sup[sup["config"] == p].groupby("num_workers").agg(ips=("images_per_s", "median"),
                                                              cpu=("cpu_core_ms_per_image", "median"),
                                                              pct=("system_cpu_pct", "median"))
        g = g[g.index > 0]  # 0 workers = loading in the training process, not a worker count
        one = g["ips"].iloc[0]
        eff = 100 * g["ips"] / (g.index * one)
        gain = g["ips"].diff() / pd.Series(g.index, index=g.index).diff()
        kw = dict(color=color[p], marker="o", markersize=4, markeredgecolor=SURFACE, label=name[p])
        d = demand.get(p)
        if d:
            a1.plot(g.index, g["ips"] / d, **kw)
            ok = g.index[g["ips"] >= MARGIN_RULE * d]
            verdict[p] = int(ok.min()) if len(ok) else None
        if p == last and projected:
            a1.plot(g.index, g["ips"] / projected, color=color[p], linestyle="--", linewidth=1.2,
                    label=f"{short(p)} vs ~{projected}/s end-of-ladder estimate")
            ok = g.index[g["ips"] >= MARGIN_RULE * projected]
            verdict[f"{p} (projected)"] = int(ok.min()) if len(ok) else None
        a2.plot(g.index, eff, **kw)
        a3.plot(g.index[1:], gain.iloc[1:], **kw)
        a4.plot(g.index, g["cpu"], **kw)
        at = g.loc[nw] if nw in g.index else None
        if at is not None:
            rows.append(f"| {name[p]} | {d:.0f} | {at.ips:.0f} | {at.ips / d:.1f}x | "
                        + (f"{at.ips / projected:.1f}x | " if p == last and projected else "- | ")
                        + f"{eff[nw]:.0f} % | {gain[nw]:.0f} | {at.cpu:.1f} | {at.pct:.0f} % |")
    a1.axhline(MARGIN_RULE, color=INK2, linestyle=":", linewidth=1.2)
    a1.set_yscale("log")
    lo, hi = a1.get_ylim()
    yt = [v for v in (1, 2, 3, 5, 10, 20, 50, 100) if lo <= v <= hi]
    a1.set_yticks(yt, [f"{v:g}x" for v in yt])
    a1.minorticks_off()
    a1.annotate(f"rule: ≥ {MARGIN_RULE:g}x the GPU demand", (1, MARGIN_RULE), xycoords=("axes fraction", "data"),
                xytext=(-2, -3), textcoords="offset points", ha="right", va="top", color=INK2, fontsize=7)
    a1.set_title("Supply ÷ GPU demand", loc="left", fontsize=9)
    a1.set_ylabel("x the demand (log)")
    a2.set_title("Parallel efficiency vs 1 worker", loc="left", fontsize=9)
    a2.set_ylabel("%")
    a2.set_ylim(0, 115)
    a3.set_title("Gain per added worker", loc="left", fontsize=9)
    a3.set_ylabel(f"{L.unit.lower()} / s per worker")
    a3.axhline(0, color=AXIS, linewidth=1)
    a4.set_title(f"CPU cost per {L.unit1}", loc="left", fontsize=9)
    a4.set_ylabel("core-ms")
    a4.set_ylim(bottom=0)
    ticks = sorted(i for i in sup["num_workers"].unique() if i > 0)
    for ax in axes.flat:
        ax.axvline(nw, color=L.color.get(next(s for s in L.stages if int(L.setting(s, "data.num_workers")) == nw),
                                         INK2), linewidth=6, alpha=0.18, zorder=0)
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelsize=7)
    for ax in (a3, a4):
        ax.set_xlabel("DataLoader workers")
    a2.annotate(f"chosen: {nw}", (nw, 112), xytext=(5, 0), textcoords="offset points", va="top", color=INK2,
                fontsize=8)
    h, lab = a1.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=7)
    fig.suptitle(f"Choosing the DataLoader worker count (chosen {nw}, shaded)", x=0.01, ha="left",
                 fontsize=10, fontweight="semibold", color=INK)
    fig.tight_layout(h_pad=1.5, w_pad=2)
    plots.save(fig, "21_worker_choice", out)
    smallest = ", ".join(f"{short(k.split(' ')[0])}{' projected' if 'projected' in k else ''} {v}"
                         for k, v in verdict.items())
    return ("How the worker count follows from loader_supply.csv (loader only, no GPU work, 30 s per point; "
            "0 workers left out). GPU demand per pipeline = the fastest measured stage it feeds in the stages suite"
            + (f"; the last pipeline is also judged against the ~{projected} {L.unit1}s/s end-of-ladder estimate"
               if projected else "")
            + f". Rule (RUNBOOK §2.1): the smallest count in the efficient part of the curve whose supply is at "
            f"least {MARGIN_RULE:g}x the demand of every stage it feeds; more workers only add throughput the GPU "
            f"cannot consume. Smallest count meeting {MARGIN_RULE:g}x: {smallest}. Chosen: {nw} (shaded): the "
            "margin column below leaves room for cold-cache runs and a faster GPU later, while past it each added "
            "worker brings fewer images/s and costs more CPU per image (the CPU has 6 P-cores; further workers "
            "share slower E-cores and one power budget).\n\n"
            f"| pipeline | GPU demand {L.unit1}s/s | supply at {nw} | margin | vs estimate | efficiency | "
            f"gain per worker | CPU ms per {L.unit1} | machine CPU |\n|---|---|---|---|---|---|---|---|---|\n"
            + "\n".join(rows))


def resnet_only(name: str, fn, text: str):
    def draw(L: Ladder, out: Path) -> str:
        if L.model != "resnet50":
            print(f"skip {name}: ResNet-50 machine figure")
            return ""
        fn(out, name)
        return text
    return draw


FIGURES = [
    ("01_throughput", fig_throughput),
    ("02_step_breakdown", fig_step_breakdown),
    ("03_phase_delta", fig_phase_delta),
    ("04_h2d_copy", fig_h2d),
    ("05_profile_counters", fig_counters),
    ("06_cpu", fig_cpu),
    ("07_gpu_power_clock", fig_power_clock),
    ("08_per_repeat", fig_per_repeat),
    ("09_runs_vs_clock", fig_runs_vs_clock),
    ("10_cold_cache", fig_cold),
    ("11_loader_supply", fig_supply),
    ("12_decode_cost", resnet_only("12_decode_cost", plots.fig_decode,
                                   "Per-image CPU cost of each input-pipeline step, one core, full-size JPEGs "
                                   "(machine_decode.csv).")),
    ("13_stability", fig_stability),
    ("14_variance", fig_variance),
    ("15_time_to_accuracy", fig_time_to_accuracy),
    ("16_latency", fig_latency),
    ("17_batch_scaling", fig_batch_scaling),
    ("18_cost", fig_cost),
    ("19_amdahl", fig_amdahl),
    ("20_amdahl_cpu_threads", resnet_only("20_amdahl_cpu_threads", plots.fig_cpu_threads,
                                          "Amdahl's law across CPU threads: ResNet-50 fwd+bwd on the CPU against "
                                          "PyTorch intra-op threads (cpu_threads.csv, best of the up/down passes), "
                                          "with the fit S(p) = 1/((1-f)+f/p) from ceilings.json.")),
    ("21_worker_choice", fig_worker_choice),
]
# Machine figures (PCIe, thermal, roofline) are not per stage: `uv run python -m analysis.plots machine`.


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", help="e.g. resnet50/stage3a_nosync (configs/ path without .toml)")
    ap.add_argument("--suite", default="stages")
    ap.add_argument("--machine", default=None, help="another machine's results (default: this machine)")
    ap.add_argument("--stability-last", type=int, default=4,
                    help="stages in the per-repeat, runs-vs-clock and stability figures (default 4)")
    ap.add_argument("--out", type=Path, default=None, help="default results/figures/<machine>/stages_<model>_<stage>")
    ap.add_argument("--price-per-hour", type=float, default=None,
                    help="GPU-hour price (e.g. a cloud rate) for the money-per-epoch panel of 18_cost")
    args = ap.parse_args()
    if args.machine:
        os.environ["HPC_MACHINE"] = args.machine
        machine_id.cache_clear()
    stage = args.stage.removeprefix("configs/").removesuffix(".toml")
    L = Ladder(stage, args.suite, args.stability_last)
    L.price_per_hour = args.price_per_hour
    out = args.out or RESULTS / "figures" / machine_id() / f"stages_{stage.replace('/', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("[0-9][0-9]_*.png"):  # a figure skipped this time must not survive from an older run
        old.unlink()
    notes = [f"# Figures: {' vs '.join(short(s) for s in L.stages)}", "",
             f"- machine: `{machine_id()}`, suite `{args.suite}`; target `{stage}`, previous `{L.previous}`",
             f"- command: `uv run python -m analysis.stage_figures {args.stage}`",
             "- colours: " + ", ".join(f"{short(s)} `{L.color[s]}`" for s in L.stages), ""]
    for name, fn in FIGURES:
        try:
            text = fn(L, out)
        except FileNotFoundError as e:
            print(f"skip {name}: missing {e.filename}")
            continue
        except (KeyError, ValueError, IndexError) as e:
            print(f"skip {name}: data incomplete ({type(e).__name__}: {e})")
            continue
        if text:
            notes += [f"## {name}.png", "", text, ""]
    (out / "figures.md").write_text("\n".join(notes), encoding="utf-8")
    print(f"wrote {out / 'figures.md'}")


if __name__ == "__main__":
    main()
