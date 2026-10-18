"""Report figures, regenerated from the committed result CSVs.

    uv run python -m analysis.plots            # every figure whose inputs exist
    uv run python -m analysis.plots machine    # one group

Style follows the dataviz reference palette: categorical slots in fixed order,
2 px lines, hairline solid grids, text in ink tokens (never series colours),
one y-axis per panel (small multiples instead of dual axes).
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hpc import RESULTS  # noqa: E402

FIG = RESULTS / "figures"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "semibold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "legend.frameon": False, "legend.labelcolor": INK2,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.markersize": 5,
})


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / name}.png")


def ceilings() -> dict:
    return json.loads((RESULTS / "machine" / "ceilings.json").read_text())


# ------------------------------------------------------------------ machine model

def fig_roofline(kernels: pd.DataFrame | None = None, name: str = "machine_roofline") -> None:
    """Empirical roofline: measured sustained ceilings at the laptop's power limit."""
    c = ceilings()["roofline"]
    bw = c["peak_dram_gbps"] * 1e9
    ai = np.logspace(-1, 3.5, 400)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    roofs = [("fp32_ieee", "FP32 (CUDA cores)"), ("tf32", "TF32 (tensor cores)"), ("bf16", "BF16 (tensor cores)")]
    for color, (mode, label) in zip(SLOTS, roofs):
        peak = c["peak_tflops"][mode]
        ax.plot(ai, np.minimum(peak * 1e12, ai * bw) / 1e12, color=color, label=label)
        ax.annotate(f"{peak:.1f} TFLOPS", (ai[-1], peak), xytext=(-4, 4), textcoords="offset points",
                    ha="right", va="bottom", color=INK2, fontsize=8)
    ax.annotate(f"DRAM {c['peak_dram_gbps']:.0f} GB/s", (0.4, 0.4 * bw / 1e12), xytext=(-14, 12),
                textcoords="offset points", rotation=33, color=INK2, fontsize=8, ha="center")
    if kernels is not None and not kernels.empty:
        for i, (label, g) in enumerate(kernels.groupby("label", sort=False)):
            ax.scatter(g["ai"], g["tflops"], s=36, color=SLOTS[3 + i], edgecolors=SURFACE, linewidths=1.5,
                       label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("Attainable TFLOPS")
    ax.set_title("Empirical roofline — RTX 3000 Ada Laptop at its 50 W limit", loc="left")
    ax.legend(loc="lower right")
    save(fig, name)


def fig_pcie() -> None:
    df = pd.read_csv(RESULTS / "raw" / "machine_pcie.csv")
    fits = ceilings()["pcie"]
    df = df[df["direction"] == "h2d"].groupby(["pinned", "bytes"], as_index=False)["t_median_s"].median()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    n = np.logspace(np.log10(df["bytes"].min()), np.log10(df["bytes"].max()), 200)
    for color, pinned in zip(SLOTS, (True, False)):
        g = df[df["pinned"] == pinned]
        key = "h2d_pinned" if pinned else "h2d_pageable"
        alpha, bw = fits[key]["alpha_us"] * 1e-6, fits[key]["bandwidth_gbps"] * 1e9
        ax.plot(n, n / (alpha + n / bw) / 1e9, color=color, alpha=0.35, linewidth=1.5)
        ax.plot(g["bytes"], g["bytes"] / g["t_median_s"] / 1e9, "o", color=color,
                markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=f"{'pinned' if pinned else 'pageable'}: α = {alpha * 1e6:.0f} µs, B = {bw / 1e9:.1f} GB/s")
    ax.axhline(fits["theoretical_gbps"], color=AXIS, linewidth=1)
    ax.annotate("PCIe Gen4 ×8 theoretical 15.75 GB/s", (df["bytes"].min(), fits["theoretical_gbps"]),
                xytext=(0, 4), textcoords="offset points", color=MUTED, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2**k for k in range(12, 29, 4)], ["4 KiB", "64 KiB", "1 MiB", "16 MiB", "256 MiB"])
    ax.set_ylim(0, 17)
    ax.set_xlabel("Transfer size")
    ax.set_ylabel("Host → device GB/s")
    ax.set_title("PCIe host→device: measured (dots) and t(n) = α + n/B fit (lines)", loc="left")
    ax.legend(loc="lower right")
    save(fig, "machine_pcie")


def fig_decode() -> None:
    df = pd.read_csv(RESULTS / "raw" / "machine_decode.csv")
    df = df[df["variant"] == df["variant"].iloc[0]].drop_duplicates("stage", keep="last")
    labels = {"read_bytes": "File read (warm cache)", "decode_pil": "JPEG decode — PIL",
              "decode_torchvision": "JPEG decode — torchvision",
              "decode+transform_uint8": "Decode + augment → uint8",
              "decode+transform_float_cpu": "Decode + augment + normalise (baseline)"}
    df = df.set_index("stage").loc[list(labels)]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    y = np.arange(len(df))
    ax.barh(y, df["ms_median"], height=0.5, color=SLOTS[0])
    for yi, v in zip(y, df["ms_median"]):
        ax.annotate(f"{v:.2f} ms  ({1e3 / v:.0f} img/s/core)", (v, yi), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=8)
    ax.set_yticks(y, [labels[s] for s in df.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, df["ms_median"].max() * 1.6)
    ax.set_xlabel("Median CPU time per Food-101 image, one core")
    ax.set_title("Input-pipeline stage cost per image", loc="left")
    save(fig, "machine_decode")


def fig_thermal() -> None:
    df = pd.read_csv(RESULTS / "raw" / "machine_thermal.csv")
    run = df["run_id"].iloc[-1]
    df = df[df["run_id"] == run]
    tel = pd.read_csv(RESULTS / "raw" / "runs" / run / "telemetry.csv")
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.6), sharex=True)
    axes[0].plot(df["t_s"], df["samples_per_s"], color=SLOTS[0])
    axes[0].set_ylim(0, df["samples_per_s"].max() * 1.15)  # zero baseline: the claim is "flat"
    axes[0].set_ylabel("images / s")
    axes[0].set_title("Sustained ResNet-50 training from a cool start (synthetic GPU data)", loc="left")
    axes[1].plot(tel["t"], tel["sm_clock"].rolling(25, min_periods=1).mean(), color=SLOTS[0])
    axes[1].set_ylim(0, 3200)
    axes[1].axhline(3105, color=AXIS, linewidth=1)
    axes[1].annotate("max SM clock 3105 MHz", (0, 3105), xytext=(2, -11), textcoords="offset points",
                     color=MUTED, fontsize=8)
    axes[1].set_ylabel("SM clock, 5 s mean (MHz)")
    axes[2].plot(tel["t"], tel["temp"].rolling(25, min_periods=1).mean(), color=SLOTS[0])
    axes[2].set_ylabel("GPU temp, 5 s mean (°C)")
    axes[2].set_xlabel("Seconds since start")
    summary = ceilings().get(f"thermal_{run.split('-')[-3]}", {})
    if summary.get("time_to_plateau_s"):
        for ax in axes:
            ax.axvline(summary["time_to_plateau_s"], color=AXIS, linewidth=1)
        axes[0].annotate(f"plateau detected at {summary['time_to_plateau_s']:.0f} s",
                         (summary["time_to_plateau_s"], axes[0].get_ylim()[0]), xytext=(4, 4),
                         textcoords="offset points", color=MUTED, fontsize=8)
    save(fig, "machine_thermal")


# ------------------------------------------------------------------ step-time breakdown

PHASES = [("data_wait_ms_mean", "Waiting for data"), ("h2d_ms_mean", "Host→device copy"),
          ("fwd_ms_mean", "Forward"), ("bwd_ms_mean", "Backward"), ("opt_ms_mean", "Optimizer"),
          ("other_ms", "Other (sync, launch gaps)")]


def fig_step_breakdown(df: pd.DataFrame, configs: dict[str, str], name: str, title: str) -> None:
    """Stacked mean step time per config (median over repeats), segments in fixed slot order."""
    df = df[df["config"].isin(configs)]
    med = df.groupby("config").median(numeric_only=True).loc[[c for c in configs if c in set(df["config"])]]
    med["other_ms"] = (med["step_ms_mean"] - med[[k for k, _ in PHASES[:-1]]].sum(axis=1)).clip(lower=0)
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(med) + 1.4))
    y = np.arange(len(med))
    left = np.zeros(len(med))
    for color, (key, label) in zip(SLOTS, PHASES):
        vals = med[key].to_numpy()
        ax.barh(y, vals, left=left, height=0.5, color=color, label=label,
                edgecolor=SURFACE, linewidth=1.5)  # 2 px surface gap between segments
        left += vals
    for yi, total, thr in zip(y, med["step_ms_mean"], med["samples_per_s"]):
        ax.annotate(f"{total:.0f} ms  ·  {thr:.0f}/s", (total, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=8)
    ax.set_yticks(y, [configs[c] for c in med.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, med["step_ms_mean"].max() * 1.3)
    ax.set_xlabel("Mean time per training step (ms), median of repeats")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18 - 0.02 * len(med)), ncol=3)
    save(fig, name)


STEP1_RESNET = {
    "s0_replay_gpu": "S0  real batch resident on GPU",
    "s0_synthetic_gpu": "S0′ random batch resident on GPU",
    "s1_replay_cpu": "S1  + H2D copy (pageable)",
    "s1_synthetic_cpu_pinned": "S1′ + H2D copy (pinned, random)",
    "r0_naive": "S2  naive loader, warm cache",
    "d0_naive_1thread": "S2  naive, 1 intra-op thread (diag)",
}
STEP1_BERT = {
    "s0_replay_gpu": "S0  real batch resident on GPU",
    "s0_synthetic_gpu": "S0′ random batch resident on GPU",
    "s1_replay_cpu": "S1  + H2D copy (pageable)",
    "b0_naive": "S2  naive: tokenise per sample, pad 128",
}


def step1_frame() -> pd.DataFrame:
    """Both Step 1 suites; naive baselines only from the pre-warmed supplement (warm_cache)."""
    base = pd.read_csv(RESULTS / "raw" / "step1_baseline.csv")
    path = RESULTS / "raw" / "step1_replay.csv"
    if not path.exists():
        return base
    rep = pd.read_csv(path)
    naive = rep["config"].isin(["r0_naive", "b0_naive"])
    return pd.concat([base[~base["config"].isin(["r0_naive", "b0_naive"])], rep], ignore_index=True) \
        if naive.any() else pd.concat([base, rep], ignore_index=True)


def fig_step1() -> None:
    df = step1_frame()
    fig_step_breakdown(df[df["run.model"] == "resnet50"], STEP1_RESNET, "step1_resnet_breakdown",
                       "ResNet-50 baseline: where each training step goes")
    fig_step_breakdown(df[df["run.model"] == "bert"], STEP1_BERT, "step1_bert_breakdown",
                       "BERT-base baseline: where each training step goes")


GROUPS = {"machine": [fig_roofline, fig_pcie, fig_decode, fig_thermal], "step1": [fig_step1]}


def main() -> None:
    groups = sys.argv[1:] or list(GROUPS)
    for g in groups:
        for fn in GROUPS[g]:
            try:
                fn()
            except FileNotFoundError as e:
                print(f"skip {fn.__name__}: missing {e.filename}")


if __name__ == "__main__":
    main()
