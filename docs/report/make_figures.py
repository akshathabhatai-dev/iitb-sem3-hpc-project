"""New figures for the final report (docs/report/figures/).

Every number below is a measured value from machine rtx4060-laptop_ultra9-185h, copied from
results/figures/<machine>/stages_resnet50_stage4c_fused_opt/figures.md (suite `stages`), from the nsys
kernel summaries aggregated by kernel type in the stage-4c analysis PDF (section 19), from the ncu
notes.md tables, and from reading the nsys timeline screenshots in results/profiles/<machine>/.

Run: uv run python docs/report/make_figures.py
"""
from math import log
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = Path(__file__).with_name("figures")
OUT.mkdir(exist_ok=True)

STAGES = ["Base", "1a", "1b", "2a", "2b", "3a", "3b", "3c", "4a", "4b", "4c"]
# stage colours used by analysis.stage_figures in every analysis PDF
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100", "#e87ba4", "#008300", "#e34948",
       "#0f9ba8", "#9a6a2f", "#5b6b7c"]
# optimisation area of each change
AREA = {"Data pipeline": "#2a78d6", "Sync + autotuning": "#e87ba4", "Precision": "#e34948",
        "Memory layout": "#0f9ba8", "Kernel fusion": "#9a6a2f"}
STAGE_AREA = [None, "Data pipeline", "Data pipeline", "Data pipeline", "Data pipeline",
              "Sync + autotuning", "Precision", "Precision", "Memory layout", "Kernel fusion",
              "Kernel fusion"]

IMG_S = [63.8, 99.1, 117.0, 117.8, 117.8, 129.7, 157.0, 274.9, 328.4, 352.4, 358.0]
STEP_X = [None, 1.553, 1.181, 1.007, 1.001, 1.101, 1.210, 1.751, 1.195, 1.073, 1.016]

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888", "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 200,
    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# 1. GPU kernel time per step by kernel type ------------------------------------------------------
KT = {  # ms per step, nsys_cuda_gpu_kern_sum.csv of each stage's capture, classified by kernel name
    "Conv/GEMM on Tensor Cores": ([0, 0, 0, 0, 0, 0, 154.7, 95.6, 84.3, 88.2, 88.3], "#c0392b"),
    "Conv/GEMM on CUDA cores (FP32, conv1)": ([340.4, 338.7, 353.1, 355.9, 351.5, 300.7, 49.8, 5.3, 5.1, 5.3, 5.2], "#2a78d6"),
    "NCHW<->NHWC transposes": ([0, 0, 0, 0, 0, 0, 22.1, 24.6, 0, 0, 0], "#1baf7a"),
    "BatchNorm fwd + bwd (cuDNN / ATen)": ([91.2, 91.2, 93.3, 91.8, 92.8, 90.8, 85.5, 54.1, 51.3, 0, 0], "#eda100"),
    "Elementwise (ReLU, add, pool, casts)": ([101.7, 101.7, 103.8, 103.6, 104.5, 102.3, 97.0, 51.5, 50.7, 3.1, 3.1], "#6250d6"),
    "Fused BN + ReLU + add (Triton)": ([0, 0, 0, 0, 0, 0, 0, 0, 0, 81.2, 81.6], "#9a6a2f"),
    "Optimizer + other": ([6.5, 6.5, 6.6, 6.5, 6.6, 6.5, 6.1, 6.2, 6.3, 6.1, 2.3], "#5b6b7c"),
}
fig, ax = plt.subplots(figsize=(10, 4.6))
bottom = [0.0] * 11
for name, (vals, c) in KT.items():
    ax.bar(STAGES, vals, bottom=bottom, color=c, label=name, width=0.72, edgecolor="white", linewidth=0.5)
    bottom = [b + v for b, v in zip(bottom, vals)]
for i, t in enumerate(bottom):
    ax.text(i, t + 8, f"{t:.0f}", ha="center", fontsize=9)
ax.set_ylabel("GPU kernel time per step (ms, nsys)")
ax.set_title("What the GPU runs: kernel time per training step by kernel type")
ax.set_ylim(0, 600)
ax.legend(fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
save(fig, "nf1_kernel_type_ladder.png")

# 2. compute vs memory-bound share of GPU time ---------------------------------------------------
comp = [a + b for a, b in zip(KT["Conv/GEMM on Tensor Cores"][0], KT["Conv/GEMM on CUDA cores (FP32, conv1)"][0])]
mem = [sum(v[0][i] for k, v in KT.items() if k in (
    "NCHW<->NHWC transposes", "BatchNorm fwd + bwd (cuDNN / ATen)", "Elementwise (ReLU, add, pool, casts)",
    "Fused BN + ReLU + add (Triton)")) for i in range(11)]
opt = KT["Optimizer + other"][0]
tot = [c + m + o for c, m, o in zip(comp, mem, opt)]
fig, ax = plt.subplots(figsize=(10, 3.4))
pc = [100 * c / t for c, t in zip(comp, tot)]
pm = [100 * m / t for m, t in zip(mem, tot)]
po = [100 * o / t for o, t in zip(opt, tot)]
ax.bar(STAGES, pc, color="#c0392b", label="Convolutions / GEMMs (math)", width=0.72)
ax.bar(STAGES, pm, bottom=pc, color="#6250d6", label="Memory-bound passes (BN, elementwise, transposes, Triton)", width=0.72)
ax.bar(STAGES, po, bottom=[a + b for a, b in zip(pc, pm)], color="#5b6b7c", label="Optimizer + other", width=0.72)
for i in range(11):
    ax.text(i, pc[i] / 2, f"{pc[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.5)
    ax.text(i, pc[i] + pm[i] / 2, f"{pm[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.5)
ax.set_ylabel("share of GPU kernel time (%)")
ax.set_ylim(0, 100)
ax.set_title("The hot spot moves from arithmetic to data movement as the math gets faster")
ax.legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
save(fig, "nf2_compute_vs_memory_share.png")

# 3. contribution of each stage to the total 5.61x (log share) -----------------------------------
total = log(IMG_S[-1] / IMG_S[0])
share = [100 * log(x) / total for x in STEP_X[1:]]
fig, ax = plt.subplots(figsize=(10, 3.6))
bars = ax.bar(STAGES[1:], share, color=[AREA[a] for a in STAGE_AREA[1:]], width=0.7)
for b, s, x in zip(bars, share, STEP_X[1:]):
    ax.text(b.get_x() + b.get_width() / 2, max(s, 0) + 0.8, f"{x:.2f}x\n{s:.1f}%", ha="center", fontsize=8.5)
ax.set_ylabel("share of ln(5.61x) (%)")
ax.set_ylim(0, 40)
ax.set_title("How much of the total 5.61x each stage contributed (step x on a log scale)")
ax.legend(handles=[Patch(color=c, label=a) for a, c in AREA.items()], fontsize=8.5, ncol=5,
          loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
save(fig, "nf3_speedup_contribution.png")

# 4. step-boundary GPU gap read from the timeline screenshots + syncs per step -------------------
GAP = [272, 55, 1.7, 1.3, 1.2, None, None, None, None, None, None]  # ms, from timeline_2steps / memcpy_h2d.png
CAUSE = ["JPEG decode\n(load)", "pageable H2D\ncopy", "loss.item()\nsync", "loss.item()\nsync", "loss.item()\nsync",
         "", "", "", "", "", ""]
SYNC = [3, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0]
BUSY = [65.8, 89.3, 99.3, 99.4, 99.4, 99.5, 99.4, 98.7, 98.8, 98.6, 98.4]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.35, 1]})
xs = range(11)
for i, g in enumerate(GAP):
    if g:
        a1.bar(i, g, color=COL[i], width=0.7)
        a1.text(i, g * 1.25, f"{g:g} ms", ha="center", fontsize=8.5)
        a1.text(i, 0.13, CAUSE[i], ha="center", fontsize=7, rotation=90, va="bottom", color="white" if g > 1 else "#333")
    else:
        a1.text(i, 0.15, "no gap\nvisible", ha="center", fontsize=7, color="#555", va="bottom")
a1.set_yscale("log")
a1.set_ylim(0.1, 1000)
a1.set_xticks(list(xs), STAGES)
a1.set_ylabel("GPU idle gap per step (ms, log)")
a1.set_title("GPU idle gap at each step boundary (screenshots)")
a2.bar(STAGES, BUSY, color=COL, width=0.7)
a2.set_ylim(60, 101)
a2.set_ylabel("GPU busy (% of profiled time)")
a2.set_title("GPU busy % (bars) and syncs per step (labels)")
for i, (b, s) in enumerate(zip(BUSY, SYNC)):
    a2.text(i, b + 0.4, f"{s}", ha="center", fontsize=8.5, color="#222")
a2.text(10.4, 63, "numbers above bars:\ncudaStreamSynchronize\ncalls per step", ha="right", fontsize=7.5, color="#555")
save(fig, "nf4_gpu_gap_and_syncs.png")

# 5. forecast vs measured ---------------------------------------------------------------------------
FC = [  # label, forecast low, forecast high, measured, kind
    ("3b TF32\n(Amdahl ceiling)", 1.0, 1.42, 1.210),
    ("3c BF16\n(forecast; ideal 2.0x)", 1.3, 1.6, 1.751),
    ("4a channels_last", 1.10, 1.15, 1.195),
    ("4b torch.compile", 1.15, 1.30, 1.073),
    ("4c fused SGD\n(Amdahl)", 1.021, 1.021, 1.016),
]
fig, ax = plt.subplots(figsize=(10, 3.4))
for i, (lab, lo, hi, m) in enumerate(FC):
    if lo == hi:  # a point forecast: draw a thin band so it stays visible
        lo, hi = lo - 0.006, hi + 0.006
    ax.plot([i, i], [lo, hi], color="#999", lw=10, solid_capstyle="butt", alpha=0.6)
    ax.scatter([i], [m], s=80, color="#c0392b", zorder=3)
    ax.text(i + 0.12, m, f"{m:.3f}x", va="center", fontsize=9)
ax.axhline(1, color="#555", lw=0.8)
ax.set_xticks(range(len(FC)), [f[0] for f in FC], fontsize=8.5)
ax.set_ylabel("step x over the previous stage")
ax.set_title("Forecast from the previous stage's profile (grey band) vs measured (red)")
ax.set_ylim(0.95, 2.05)
ax.axhline(2.0, color="#c0392b", lw=0.7, ls="--")
ax.text(1.12, 2.0, "BF16 ideal 2.0x", fontsize=7.5, va="bottom", color="#c0392b")
save(fig, "nf5_forecast_vs_measured.png")

# 6. Nsight Compute speed-of-light map -------------------------------------------------------------
NCU = [  # (stage, short name, SM %, Memory %, tensor %)
    ("Base", "wgrad_alg0", 53.0, 52.9, 0), ("Base", "dgrad", 70.8, 80.1, 0), ("Base", "conv1 scudnn", 73.3, 55.5, 0),
    ("Base", "add", 6.9, 91.7, 0),
    ("3a", "wgrad_alg1", 54.7, 64.3, 0), ("3a", "splitK_interior", 49.6, 72.8, 0), ("3a", "bn_bw", 34.8, 79.5, 0),
    ("3b", "TF32 gemm nt", 44.6, 31.3, 44.6), ("3b", "TF32 gemm nn", 22.7, 83.7, 22.7),
    ("3b", "TF32 xmma wgrad", 37.9, 21.9, 37.9), ("3b", "TF32 xmma fprop", 47.0, 30.5, 47.0),
    ("3b", "nchwToNhwc", 21.8, 91.7, 0), ("3b", "relu bwd", 8.6, 95.6, 0),
    ("3c", "BF16 xmma wgrad", 45.6, 45.6, 45.6), ("3c", "BF16 xmma fprop", 44.3, 54.4, 44.3),
    ("3c", "BF16 gemm nn", 38.3, 39.5, 38.3), ("3c", "BN bwd (ATen)", 70.4, 42.2, 0),
    ("3c", "add (BF16)", 14.2, 92.0, 0), ("3c", "relu bwd (BF16)", 19.4, 95.8, 0),
]
OFF = {"TF32 xmma fprop": (4, -10), "TF32 gemm nt": (-62, 4), "relu bwd": (-38, 5), "add": (-6, 7),
       "relu bwd (BF16)": (4, 4), "conv1 scudnn": (4, 4), "nchwToNhwc": (4, -9)}
SC = {"Base": COL[0], "3a": COL[5], "3b": COL[6], "3c": COL[7]}
fig, ax = plt.subplots(figsize=(8.6, 5.6))
ax.fill_between([0, 100], [60, 60], [100, 100], color="#6250d6", alpha=0.06)
ax.fill_betweenx([0, 100], [60, 60], [100, 100], color="#c0392b", alpha=0.06)
ax.text(2, 61.5, "memory-bound region (memory > 60 %)", fontsize=8, color="#6250d6")
ax.text(98, 3, "compute-bound region (SM > 60 %)", fontsize=8, color="#c0392b", ha="right")
ax.text(2, 3, "latency-bound: neither unit\nabove 60 % (low occupancy, tails)", fontsize=8, color="#555")
for st, n, sm, mm, tc in NCU:
    ax.scatter(sm, mm, s=60 if tc == 0 else 110, color=SC[st], marker="o" if tc == 0 else "*", zorder=3,
               edgecolor="white", linewidth=0.6)
    dx, dy = OFF.get(n, (4, 3))
    ax.annotate(n, (sm, mm), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color="#333")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xlabel("Compute (SM) throughput, % of peak")
ax.set_ylabel("Memory throughput, % of peak")
ax.set_title("Nsight Compute speed of light, every profiled kernel (clocks locked at 1.62 GHz)")
ax.legend(handles=[Patch(color=c, label={"Base": "baseline (FP32)", "3a": "3a (FP32, autotuned)",
                                         "3b": "3b (TF32)", "3c": "3c (BF16)"}[s]) for s, c in SC.items()]
          + [plt.Line2D([], [], marker="*", ls="", color="#444", markersize=10, label="Tensor Core kernel")],
          fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
save(fig, "nf6_ncu_speed_of_light.png")

# 0. measured roofline of this machine (analysis.plots' machine_roofline.png carries a hard-coded title
#    naming the other laptop, so the report draws its own from the same ceilings.json)
import json  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ceil = json.loads((ROOT / "results/machine/rtx4060-laptop_ultra9-185h/ceilings.json").read_text())["roofline"]
bw = ceil["peak_dram_gbps"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ai = [10 ** (i / 20) for i in range(-20, 81)]
for key, lab, c in [("fp32_ieee", "FP32 (CUDA cores)", "#2a78d6"), ("tf32", "TF32 (Tensor Cores)", "#eb6834"),
                    ("bf16", "BF16 (Tensor Cores)", "#1baf7a")]:
    pk = ceil["peak_tflops"][key]
    ax.plot(ai, [min(pk, a * bw / 1000) for a in ai], color=c, lw=2.2, label=f"{lab}: {pk:.1f} TFLOPS")
    r = ceil["ridge_flop_per_byte"][key]
    ax.scatter([r], [pk], color=c, s=25, zorder=3)
    ax.annotate(f"ridge {r:.0f}", (r, pk), xytext=(-8, 6), textcoords="offset points", fontsize=7.5, color=c, ha="right")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Arithmetic intensity (FLOP / byte)")
ax.set_ylabel("Attainable TFLOPS")
ax.text(0.15, 0.06, f"DRAM {bw:.0f} GB/s", rotation=33, fontsize=8, color="#444")
ax.set_title("Measured roofline: RTX 4060 Laptop GPU at its 50 W limit")
ax.legend(fontsize=8, loc="lower right", frameon=False)
save(fig, "nf0_roofline_rtx4060.png")


# 7-9. Two machines (report v2) ---------------------------------------------------------------------
# Medians from `uv run python -m analysis.tables --machine <id>` (suite `stages`, 5 runs per stage) and
# per-config means of the NVML telemetry from `tools.query_results --machine <id> --suite stages --summary`.
# The two machines are never mixed in one speedup: each step x is against the same machine's parent stage.
ADA = "#7a3fb0"
G4060 = "#2a78d6"
IMG_ADA = [79.7, 113.3, 117.9, 117.6, 117.5, 142.1, 179.0, 338.9, 413.4, 428.2, 434.6]
STEP_ADA = [None, 1.42, 1.04, 1.00, 1.00, 1.21, 1.26, 1.89, 1.22, 1.04, 1.01]
TEL = {  # stage-mean telemetry per machine: power limit W, SM clock MHz, memory clock MHz
    "4060": ([50] * 11,
             [2028, 1725, 1659, 1677, 1674, 1713, 1734, 1740, 1740, 1764, 1770],
             [7001] * 6 + [8001] * 5),
    "Ada": ([38.5, 48.4, 49.6, 49.4, 49.8, 49.9, 49.0, 49.6, 49.9, 49.6, 49.9],
            [1560, 1776, 1803, 1794, 1779, 1626, 1479, 1551, 1560, 1770, 1839],
            [5471] * 5 + [6695, 7801, 7801, 7801, 7001, 7001]),
}
x = list(range(11))
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)
w = 0.4
ax.bar([i - w / 2 for i in x], IMG_S, w, color=G4060, label="RTX 4060 Laptop (24 SMs)")
ax.bar([i + w / 2 for i in x], IMG_ADA, w, color=ADA, label="RTX 3000 Ada Laptop (36 SMs)")
for i in x:
    ax.text(i - w / 2, IMG_S[i] + 5, f"{IMG_S[i]:.0f}", ha="center", fontsize=7.2, color=G4060)
    ax.text(i + w / 2, IMG_ADA[i] + 5, f"{IMG_ADA[i]:.0f}", ha="center", fontsize=7.2, color=ADA)
ax.axhline(117.5, color="#999", ls="--", lw=1, label="FP32 GPU-only ceiling, ~118 img/s on both")
ax.set_ylabel("Training throughput (img/s)")
ax.set_title("Same ladder, two laptops: median throughput per stage (5 runs each)")
ax.legend(fontsize=8.5, loc="upper left", frameon=False)
ratio = [a / b for a, b in zip(IMG_ADA, IMG_S)]
ax2.plot(x, ratio, color="#333", marker="o", lw=1.8)
ax2.axhline(1, color="#999", lw=1)
for i, r in enumerate(ratio):
    ax2.annotate(f"{r:.2f}", (i, r), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5)
ax2.set_ylim(0.9, 1.35)
ax2.set_ylabel("Ada / 4060")
ax2.set_xticks(x, STAGES)
ax2.set_xlabel("Stage (cumulative)")
save(fig, "nf7_machines_throughput.png")

fig, ax = plt.subplots(figsize=(10, 3.6))
sx = x[1:]
ax.bar([i - w / 2 for i in sx], STEP_X[1:], w, color=G4060, label="RTX 4060 Laptop")
ax.bar([i + w / 2 for i in sx], STEP_ADA[1:], w, color=ADA, label="RTX 3000 Ada Laptop")
for i in sx:
    ax.text(i - w / 2, STEP_X[i] + 0.02, f"{STEP_X[i]:.2f}", ha="center", fontsize=7.2, color=G4060)
    ax.text(i + w / 2, STEP_ADA[i] + 0.02, f"{STEP_ADA[i]:.2f}", ha="center", fontsize=7.2, color=ADA)
ax.axhline(1, color="#999", lw=1)
ax.set_ylim(0.9, 2.05)
ax.set_xticks(sx, STAGES[1:])
ax.set_ylabel("step x (vs parent stage)")
ax.set_title("What each single change bought on each machine")
ax.legend(fontsize=8.5, loc="upper left", frameon=False)
save(fig, "nf8_machines_step_x.png")

fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
for k, (lab, yl) in enumerate([("GPU power limit (W)", (30, 52)), ("SM clock, median (MHz)", (1400, 2100)),
                              ("Memory clock, median (MHz)", (5000, 8300))]):
    a = axs[k]
    a.plot(x, TEL["4060"][k], color=G4060, marker="o", lw=1.8, label="RTX 4060")
    a.plot(x, TEL["Ada"][k], color=ADA, marker="s", lw=1.8, label="RTX 3000 Ada")
    a.set_title(lab, fontsize=10)
    a.set_ylim(*yl)
    a.set_xticks(x, STAGES, fontsize=7.5)
axs[0].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("NVML telemetry during the timed windows (stage means)", fontsize=11, fontweight="bold")
fig.tight_layout()
save(fig, "nf9_machines_telemetry.png")
