"""Report figures, regenerated from this machine's committed result CSVs (results/figures/<machine>/).

    uv run python -m analysis.plots            # every figure whose inputs exist
    uv run python -m analysis.plots machine    # one group

Style follows the dataviz reference palette: categorical slots in fixed order,
2 px lines, hairline solid grids, text in ink tokens (never series colours),
one y-axis per panel (small multiples instead of dual axes).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hpc import RESULTS  # noqa: E402
from hpc.machine import machine_dir, machine_id, raw_dir  # noqa: E402

FIG = RESULTS / "figures" / machine_id()  # per machine, like the CSVs it is drawn from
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


def save(fig, name: str, out: Path | None = None) -> None:
    out = out or FIG
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.png")


def ceilings() -> dict:
    return json.loads((machine_dir() / "ceilings.json").read_text())


# ------------------------------------------------------------------ machine model

def fig_roofline() -> None:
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
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("Attainable TFLOPS")
    ax.set_title("Empirical roofline — RTX 3000 Ada Laptop at its 50 W limit", loc="left")
    ax.legend(loc="lower right")
    save(fig, "machine_roofline")


def fig_pcie(out: Path | None = None, name: str = "machine_pcie") -> None:
    df = pd.read_csv(raw_dir() / "machine_pcie.csv")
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
    save(fig, name, out)


def fig_decode(out: Path | None = None, name: str = "machine_decode") -> None:
    df = pd.read_csv(raw_dir() / "machine_decode.csv")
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
    save(fig, name, out)


def fig_thermal(out: Path | None = None, name: str = "machine_thermal") -> None:
    df = pd.read_csv(raw_dir() / "machine_thermal.csv")
    run = df["run_id"].iloc[-1]
    df = df[df["run_id"] == run]
    tel = pd.read_csv(raw_dir() / "runs" / run / "telemetry.csv")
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
    save(fig, name, out)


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
    axis_h_in = ax.get_position().height * fig.get_figheight()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.55 / axis_h_in), ncol=3)  # fixed 0.55 in below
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
    base = pd.read_csv(raw_dir() / "step1_baseline.csv")
    path = raw_dir() / "step1_replay.csv"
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


# ------------------------------------------------------------------ data pipeline

def fig_padding() -> None:
    """BERT: how much of the computed sequence is padding, per policy (+ SST-2 length histogram)."""
    pol = pd.read_csv(raw_dir() / "padding.csv").drop_duplicates("policy", keep="last")
    hist = pd.read_csv(raw_dir() / "padding_lengths.csv").drop_duplicates("tokens", keep="last")
    labels = {"pad_to_128": "Pad every sentence to 128 (baseline)", "dynamic_x8": "Dynamic: batch max, ×8",
              "buckets_16_32_64_128": "Length buckets 16/32/64/128"}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.2), gridspec_kw={"height_ratios": [1, 1.2]})
    a1.bar(hist["tokens"], hist["sentences"], width=1.0, color=SLOTS[0])
    a1.axvline(128, color=AXIS, linewidth=1)
    a1.annotate("baseline pads everything to 128", (128, a1.get_ylim()[1] * 0.8), xytext=(-4, 0),
                textcoords="offset points", ha="right", color=MUTED, fontsize=8)
    a1.set_xlabel("Tokens per SST-2 sentence")
    a1.set_ylabel("Sentences")
    a1.set_title("SST-2 sentences are short: padding to 128 computes mostly [PAD]", loc="left")
    y = np.arange(len(pol))
    a2.barh(y, 100 * pol["compute_vs_pad128"], height=0.5, color=SLOTS[0])
    for yi, (_, r) in zip(y, pol.iterrows()):
        a2.annotate(f"{100 * r['compute_vs_pad128']:.0f}% of baseline token-compute · "
                    f"{100 * r['padded_frac']:.0f}% padding · {int(r['distinct_shapes'])} shape(s)",
                    (100 * r["compute_vs_pad128"], yi), xytext=(4, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=8)
    a2.set_yticks(y, [labels.get(p, p) for p in pol["policy"]])
    a2.invert_yaxis()
    a2.grid(axis="y", visible=False)
    a2.set_xlim(0, 230)
    a2.set_xlabel("Token positions computed, % of pad-to-128")
    fig.tight_layout()
    save(fig, "data_padding")


def fig_supply_demand() -> None:
    """Loader supply (img/s vs workers) against the GPU's demand at each compute level."""
    sup = pd.read_csv(raw_dir() / "loader_supply.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for color, (cfg, g) in zip(SLOTS, sup.groupby("config", sort=False)):
        g = g.groupby("num_workers", as_index=False)["images_per_s"].median()
        ax.plot(g["num_workers"], g["images_per_s"], "o-", color=color, label=f"supply: {cfg}",
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    demand = {}
    s1 = raw_dir() / "step1_replay.csv"
    if s1.exists():
        d = pd.read_csv(s1)
        # by name, not path: the Step-1 rows predate the move into configs/resnet50/step1/
        rows = d[(d["config"] == "s0_replay_gpu") & (d["run.model"] == "resnet50")]
        demand["FP32 (naive compute)"] = rows["samples_per_s"].median()
    fm = raw_dir() / "final_matrix.csv"
    if fm.exists():
        d = pd.read_csv(fm)
        for key, label in (("stage4a_channels_last[compute]", "BF16 + NHWC"),
                           ("stage4c_fused_opt[compute]", "BF16 + NHWC + compile")):
            rows = d[d["config"] == f"s0_replay_gpu+{key}"]
            if len(rows):
                demand[label] = rows["samples_per_s"].median()
    # demand lines often sit within a few img/s of each other, so they are told apart by line style in the
    # legend rather than by text labels on the plot (which overprinted each other and the legend)
    styles = ["--", ":", "-."]
    shown = sorted(((v, k) for k, v in demand.items() if v == v), key=lambda t: -t[0])
    for i, (value, label) in enumerate(shown):
        ax.axhline(value, color=MUTED, linewidth=1.2, linestyle=styles[i % len(styles)],
                   label=f"GPU demand, {label}: {value:.0f}/s")
    ax.set_xlabel("DataLoader worker processes")
    ax.set_ylabel("Images / s delivered (no GPU work)")
    ax.set_ylim(0, sup["images_per_s"].max() * 1.35)  # headroom so the upper-left legend clears the curves
    ax.set_title("Input-pipeline supply vs GPU demand (input-bound where supply < demand)", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "data_supply_vs_demand")


# ------------------------------------------------------------------ final campaign

def _suite_order(suite: str) -> list[str]:
    import tomllib
    return tomllib.loads((RESULTS.parent / "configs" / "suites" / f"{suite}.toml").read_text())["configs"]


def fig_waterfall(model: str) -> None:
    """Cumulative ladder: median throughput per rung, speedup vs baseline annotated."""
    df = pd.read_csv(raw_dir() / "stages.csv", low_memory=False)
    order = [c for c in _suite_order("stages") if f"/{model}/" in c]
    med = df.groupby("config_file")["samples_per_s"].median().reindex(order).dropna()
    base = med.iloc[0]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(med))
    ax.bar(x, med.to_numpy(), width=0.55, color=SLOTS[0])
    for xi, v in zip(x, med):
        ax.annotate(f"{v:.0f}/s\n×{v / base:.2f}", (xi, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color=INK2, fontsize=8)
    ax.set_xticks(x, [Path(c).stem for c in med.index], rotation=20, ha="right")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, med.max() * 1.25)
    ax.set_ylabel("Samples / s (median of repeats)")
    ax.set_title(f"{model}: each optimisation applied cumulatively", loc="left")
    save(fig, f"final_waterfall_{model}")


def fig_matrix() -> None:
    """Data level x compute level heatmap (single-hue sequential)."""
    df = pd.read_csv(raw_dir() / "final_matrix.csv")
    rows = {"baseline": "naive loader", "stage1b_prefetch": "tuned loader", "stage2b_shards": "full loader"}
    # column key = what is appended to the row config ("" = the row alone, i.e. naive FP32 compute)
    cols = {"": "FP32", "+stage4a_channels_last[compute]": "BF16 + NHWC",
            "+stage4c_fused_opt[compute]": "+ compile"}
    grid = np.full((3, 3), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            sel = df[df["config"] == f"{r}{c}"]["samples_per_s"]
            if len(sel):
                grid[i, j] = sel.median()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#3987e5", "#0d366b"])
    im = ax.imshow(grid, cmap=cmap)
    for i in range(3):
        for j in range(3):
            if grid[i, j] == grid[i, j]:
                light = im.norm(grid[i, j]) < 0.5
                ax.text(j, i, f"{grid[i, j]:.0f}/s", ha="center", va="center",
                        color=INK if light else "#ffffff", fontsize=10)
    ax.set_xticks(range(3), list(cols.values()))
    ax.set_yticks(range(3), list(rows.values()))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("ResNet-50 images/s: faster compute only pays once the loader keeps up", loc="left")
    save(fig, "final_matrix")


def fig_stall_before_after(model: str) -> None:
    from hpc.config import ancestors
    df = pd.read_csv(raw_dir() / "stages.csv", low_memory=False)
    df = df[df["run.model"] == model]
    last = ancestors(f"{model}/final")[0].split("/", 1)[1]  # final.toml only points at the last stage
    fig_step_breakdown(df, {"baseline": "baseline (naive)", last: f"final = {last} (all optimisations)"},
                       f"final_breakdown_{model}", f"{model}: where each step goes, before vs after")


def fig_variance() -> None:
    """Run-to-run spread: each repeat's throughput relative to its config's median."""
    df = pd.read_csv(raw_dir() / "stages.csv", low_memory=False)
    order = _suite_order("stages")
    df["rel"] = df["samples_per_s"] / df.groupby("config_file")["samples_per_s"].transform("median")
    present = [c for c in order if c in set(df["config_file"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, c in enumerate(present):
        v = 100 * (df[df["config_file"] == c]["rel"] - 1)
        ax.scatter(np.full(len(v), i), v, s=30, color=SLOTS[0], edgecolors=SURFACE, linewidths=1.5, zorder=3)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xticks(range(len(present)), [c.replace("configs/", "").replace(".toml", "") for c in present],
                  rotation=30, ha="right")
    ax.set_ylabel("% from config median")
    ax.set_title("Repeat-to-repeat variation (5 repeats per config)", loc="left")
    save(fig, "final_variance")


def fig_time_to_accuracy(model: str) -> None:
    df = pd.read_csv(raw_dir() / "converge.csv")
    df = df[df["model"] == model]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for color, (run_id, g) in zip(SLOTS, df.groupby("run_id", sort=False)):
        curve = g[g["val_set"] != "full"] if (g["val_set"] != "full").any() else g  # per-epoch subset curve
        curve = curve.sort_values("epoch")
        ax.plot(curve["train_s_cum"] / 60, 100 * curve["val_acc"], "o-", color=color,
                label=f"{g['config'].iloc[0]} (seed {g['seed'].iloc[0]})", markeredgecolor=SURFACE)
    ax.set_xlabel("Training time (minutes, excluding evaluation)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title(f"{model}: accuracy vs wall-clock (time-to-accuracy)", loc="left")
    ax.legend(loc="lower right")
    save(fig, f"final_time_to_accuracy_{model}")


def fig_max_batch() -> None:
    df = pd.read_csv(raw_dir() / "max_batch.csv")
    best = df.groupby(["model", "precision", "channels_last"], as_index=False)["max_ok_batch"].max()
    labels = [f"{r.model} {r.precision}{' NHWC' if r.channels_last else ''}" for r in best.itertuples()]
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(best) + 1.2))
    y = np.arange(len(best))
    ax.barh(y, best["max_ok_batch"], height=0.5, color=SLOTS[0])
    for yi, v in zip(y, best["max_ok_batch"]):
        ax.annotate(f"{v}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center", color=INK2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Largest batch that trains in 8 GB (multiple of 8)")
    ax.set_title("Memory efficiency: max batch per precision", loc="left")
    save(fig, "final_max_batch")


def fig_cpu_threads(out: Path | None = None, name: str = "cpu_thread_scaling") -> None:
    df = pd.read_csv(raw_dir() / "cpu_threads.csv")
    best = df.groupby("threads", as_index=False)["images_per_s"].max()
    best["speedup"] = best["images_per_s"] / best.loc[best["threads"] == 1, "images_per_s"].iloc[0]
    f = ceilings().get("cpu_threads", {}).get("amdahl_parallel_fraction")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    p = np.linspace(1, best["threads"].max(), 100)
    ax.plot(p, p, color=AXIS, linewidth=1)
    ax.annotate("ideal (linear)", (p[-1], p[-1]), xytext=(-4, -12), textcoords="offset points", ha="right",
                color=MUTED, fontsize=8)
    if f:
        ax.plot(p, 1 / ((1 - f) + f / p), color=SLOTS[0], alpha=0.35, linewidth=1.5)
    ax.plot(best["threads"], best["speedup"], "o", color=SLOTS[0], markeredgecolor=SURFACE, markeredgewidth=1.5,
            label=f"measured; Amdahl fit f = {f:.2f}" if f else "measured")
    ax.axvline(12, color=AXIS, linewidth=1)
    ax.annotate("6 P-cores = 12 threads", (12, ax.get_ylim()[1] * 0.9), xytext=(4, 0), textcoords="offset points",
                color=MUTED, fontsize=8)
    ax.set_xlabel("PyTorch intra-op threads")
    ax.set_ylabel("Speedup vs 1 thread")
    ax.set_title("ResNet-50 training on the CPU: strong scaling on a hybrid P/E-core CPU", loc="left")
    ax.legend(loc="upper left")
    save(fig, name, out)


MARGIN_RULE = 3.0  # RUNBOOK §2.1: supply must cover the GPU demand of every stage it feeds with >= ~3x margin
PIPELINES = {"resnet50/baseline": "JPEG files, float", "resnet50/stage2a_uint8_gpu": "JPEG files, uint8",
             "resnet50/stage2b_shards": "shards, uint8"}


def fig_worker_choice(model: str = "resnet50", out: Path | None = None, name: str = "data_worker_choice") -> None:
    """Why the ladder has the DataLoader worker count it has (RUNBOOK §2.1): supply / demand margin, parallel
    efficiency, gain per added worker and CPU cost against workers, for every loader_supply pipeline, the chosen
    count shaded. Also writes <name>.md with the numbers. The same for every stage, so drawn once here."""
    from analysis.stage_figures import EXPECTED_DEMAND, UNIT, short, stage_colors, tick  # noqa: PLC0415
    from analysis.tables import compute, config_name  # noqa: PLC0415
    from hpc.config import ancestors, load  # noqa: PLC0415
    unit, unit1 = UNIT.get(model, ("Samples", "sample"))
    summary = compute("stages")
    sup = pd.read_csv(raw_dir() / "loader_supply.csv")
    sup["config"] = sup["config_file"].map(config_name)
    sup = sup[sup["config"].str.startswith(f"{model}/")]
    if sup.empty:
        print(f"skip {name}: no loader_supply rows for {model}")
        return
    pipes = list(dict.fromkeys(sup["config"]))
    # GPU demand per pipeline: the fastest measured stage (whole suite) that this pipeline feeds
    fed: dict[str, list[str]] = {}
    for s in summary.index:
        if s.startswith(f"{model}/"):
            feed = next((c for c in [s, *ancestors(s)] if c in pipes), None)
            if feed:
                fed.setdefault(feed, []).append(s)
    demand = {p: summary.loc[fed[p], "samples_per_s"].max() for p in pipes if p in fed}
    last = pipes[-1]  # the pipeline the rest of the ladder runs on: also judged against the end-of-ladder estimate
    projected = EXPECTED_DEMAND.get(model)
    order = [config_name(c) for c in _suite_order("stages") if f"/{model}/" in c]
    workers = {s: int(load(RESULTS.parent / "configs" / f"{s}.toml")["data"].get("num_workers", 0)) for s in order}
    chosen = next((s for s in order if workers[s] > 0), None)
    if chosen is None:
        print(f"skip {name}: no {model} stage uses DataLoader workers")
        return
    nw = workers[chosen]
    pal = stage_colors(model)
    color = {p: pal.get(p, SLOTS[i]) for i, p in enumerate(pipes)}
    label_of = {p: f"{PIPELINES.get(p, short(p))} ({tick(p)})" for p in pipes}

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
        kw = dict(color=color[p], marker="o", markersize=4, markeredgecolor=SURFACE, label=label_of[p])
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
            rows.append(f"| {label_of[p]} | {d:.0f} | {at.ips:.0f} | {at.ips / d:.1f}x | "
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
    a3.set_ylabel(f"{unit.lower()} / s per worker")
    a3.axhline(0, color=AXIS, linewidth=1)
    a4.set_title(f"CPU cost per {unit1}", loc="left", fontsize=9)
    a4.set_ylabel("core-ms")
    a4.set_ylim(bottom=0)
    ticks = sorted(i for i in sup["num_workers"].unique() if i > 0)
    for ax in axes.flat:
        ax.axvline(nw, color=pal.get(chosen, INK2), linewidth=6, alpha=0.18, zorder=0)
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelsize=7)
    for ax in (a3, a4):
        ax.set_xlabel("DataLoader workers")
    a2.annotate(f"chosen: {nw}", (nw, 112), xytext=(5, 0), textcoords="offset points", va="top", color=INK2,
                fontsize=8)
    h, lab = a1.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=7)
    fig.suptitle(f"Choosing the DataLoader worker count (stage {short(chosen)}: {nw}, shaded)", x=0.01, ha="left",
                 fontsize=10, fontweight="semibold", color=INK)
    fig.tight_layout(h_pad=1.5, w_pad=2)
    save(fig, name, out)
    smallest = ", ".join(f"{short(k.split(' ')[0])}{' projected' if 'projected' in k else ''} {v}"
                         for k, v in verdict.items())
    text = ("How the worker count follows from loader_supply.csv (loader only, no GPU work, 30 s per point; "
            "0 workers left out). GPU demand per pipeline = the fastest measured stage it feeds in the stages suite"
            + (f"; the last pipeline is also judged against the ~{projected} {unit1}s/s end-of-ladder estimate"
               if projected else "")
            + f". Rule (RUNBOOK §2.1): the smallest count in the efficient part of the curve whose supply is at "
            f"least {MARGIN_RULE:g}x the demand of every stage it feeds; more workers only add throughput the GPU "
            f"cannot consume. Smallest count meeting {MARGIN_RULE:g}x: {smallest}. Chosen: {nw} (shaded): the "
            "margin column below leaves room for cold-cache runs and a faster GPU later, while past it each added "
            "worker brings fewer images/s and costs more CPU per image (the CPU has 6 P-cores; further workers "
            "share slower E-cores and one power budget).\n\n"
            f"| pipeline | GPU demand {unit1}s/s | supply at {nw} | margin | vs estimate | efficiency | "
            f"gain per worker | CPU ms per {unit1} | machine CPU |\n|---|---|---|---|---|---|---|---|---|\n"
            + "\n".join(rows))
    md = (out or FIG) / f"{name}.md"
    md.write_text(f"# {name}.png\n\n- machine: `{machine_id()}`; command: `uv run python -m analysis.plots data`\n\n"
                  + text + "\n", encoding="utf-8")
    print(f"wrote {md}")


def _named(fn, *args):
    def call():
        return fn(*args)
    call.__name__ = f"{fn.__name__}({', '.join(args)})" if args else fn.__name__
    return call


GROUPS = {
    "machine": [fig_roofline, fig_pcie, fig_decode, fig_thermal],
    "step1": [fig_step1],
    "data": [fig_padding, fig_supply_demand, fig_worker_choice],
    "final": [_named(fig_waterfall, "resnet50"), _named(fig_waterfall, "bert"), fig_matrix,
              _named(fig_stall_before_after, "resnet50"), _named(fig_stall_before_after, "bert"), fig_variance,
              _named(fig_time_to_accuracy, "resnet50"), _named(fig_time_to_accuracy, "bert"),
              fig_max_batch, fig_cpu_threads],
}


def main() -> None:
    groups = sys.argv[1:] or list(GROUPS)
    for g in groups:
        for fn in GROUPS[g]:
            try:
                fn()
            except FileNotFoundError as e:
                print(f"skip {fn.__name__}: missing {e.filename}")
            except (KeyError, ValueError, IndexError) as e:
                print(f"skip {fn.__name__}: data incomplete ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
