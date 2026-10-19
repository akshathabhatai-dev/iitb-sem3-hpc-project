"""Nsight Compute raw export -> per-kernel roofline coordinates.

    uv run python -m analysis.ncu results/profiles/final/resnet50/ncu/<stamp>

Reads ncu_raw.csv (written by tools.profile --tool ncu) and writes ncu_kernels.csv beside it:
    kernel, duration_s, dram_bytes, simt_flops, tensor_flops (estimate), flops,
    arithmetic_intensity (FLOP/byte), achieved_tflops, tensor_pipe_pct, sm_sol_pct, dram_sol_pct

FLOP accounting
    SIMT: FMA = 2 FLOP, ADD/MUL = 1; half-precision instructions are paired (x2 elements).
    Tensor cores: ncu counts warp-level HMMA instructions, not FLOPs. Estimated as 4096 FLOP
    per instruction for 16-bit inputs (mma.m16n8k16) and 2048 for TF32 (mma.m16n8k8), chosen
    from the kernel name. Cross-check against the roofline section in the ncu GUI.
ncu locks clocks to base frequency: absolute rates are lower than during training, so use
these numbers for placement on the roofline and for ratios, not for durations.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

PREFIX = {"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "m": 1e-3, "u": 1e-6, "n": 1e-9}
BASE_UNITS = {"second", "byte", "inst", "cycle", "", "%", "warp", "thread"}


def scale(unit: str) -> float:
    unit = (unit or "").strip()
    if unit in BASE_UNITS:
        return 1.0
    if unit and unit[0] in PREFIX and unit[1:] in BASE_UNITS:
        return PREFIX[unit[0]]
    return 1.0


def num(value: str) -> float:
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return float("nan")


def load_raw(path: Path) -> pd.DataFrame:
    """ncu --page raw --csv: header row, unit row, one row per profiled kernel launch."""
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = [r for r in csv.reader(f) if r]
    start = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    header, units, data = rows[start], rows[start + 1], rows[start + 2:]
    out = []
    for r in data:
        rec = {}
        for h, u, v in zip(header, units, r):
            rec[h] = v if h in ("Kernel Name", "ID", "Process Name") else num(v) * scale(u)
        out.append(rec)
    return pd.DataFrame(out)


def col(df: pd.DataFrame, *names: str) -> pd.Series:
    for n in names:
        if n in df:
            return df[n].fillna(0)
    return pd.Series(0.0, index=df.index)


def first_matching(df: pd.DataFrame, *needles: str) -> pd.Series:
    for c in df.columns:
        if all(n in c for n in needles):
            return df[c]
    return pd.Series(float("nan"), index=df.index)


def kernels(profile_dir: Path) -> pd.DataFrame:
    df = load_raw(profile_dir / "ncu_raw.csv")
    sass = "smsp__sass_thread_inst_executed_op_{}_pred_on.sum"
    simt = (2 * col(df, sass.format("ffma")) + col(df, sass.format("fadd")) + col(df, sass.format("fmul"))
            + 2 * (2 * col(df, sass.format("hfma")) + col(df, sass.format("hadd")) + col(df, sass.format("hmul"))))
    hmma = col(df, "sm__inst_executed_pipe_tensor_op_hmma.sum")
    name = df["Kernel Name"].str.lower()
    per_inst = name.str.contains("tf32|1688").map({True: 2048, False: 4096})
    tensor = hmma * per_inst
    dram = col(df, "dram__bytes.sum") if "dram__bytes.sum" in df else \
        col(df, "dram__bytes_read.sum") + col(df, "dram__bytes_write.sum")
    dur = col(df, "gpu__time_duration.sum")
    flops = simt + tensor
    out = pd.DataFrame({
        "kernel": df["Kernel Name"].str.slice(0, 120),
        "duration_s": dur, "dram_bytes": dram, "simt_flops": simt, "tensor_flops": tensor, "flops": flops,
        "arithmetic_intensity": flops / dram.where(dram > 0),
        "achieved_tflops": flops / dur.where(dur > 0) / 1e12,
        "tensor_pipe_pct": first_matching(df, "pipe_tensor", "pct_of_peak"),
        "sm_sol_pct": col(df, "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "dram_sol_pct": col(df, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                            "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
    })
    out.to_csv(profile_dir / "ncu_kernels.csv", index=False)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        k = kernels(Path(d))
        print(k.to_string(index=False, max_colwidth=60))
