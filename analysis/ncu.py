"""Nsight Compute raw export -> per-kernel roofline coordinates.

    uv run python -m analysis.ncu results/profiles/final/resnet50/ncu/<stamp>

Reads every ncu_raw*.csv in the folder (tools.profile --tool ncu writes one per kernel
family) and writes ncu_kernels.csv beside them:
    kernel, duration_s, dram_bytes, simt_flops, tensor_flops, flops,
    arithmetic_intensity (FLOP / DRAM byte), achieved_tflops, tensor_pipe_pct, sm_sol_pct, dram_sol_pct

FLOP accounting (metric names verified against Nsight Compute 2026.3 on this GPU)
    tensor cores: sum of sm__ops_path_tensor_src_*.sum -- ncu counts tensor "ops" as FLOPs
                  (one FMA = 2); sanity-checked: a BF16 GEMM at 51.8 % tensor-pipe activity runs
                  519 ops/cycle/SM, i.e. ~1000 at 100 %, matching the measured BF16 peak.
    SIMT:         smsp__sass_thread_inst_executed_op_{ffma,fadd,fmul,hfma,hadd,hmul}_pred_on rates
                  (per elapsed cycle) x sm__cycles_elapsed.avg; FMA = 2 FLOP, half2 ops count twice.
ncu locks clocks to base frequency: absolute rates are lower than during training, so use
these numbers for roofline placement and ratios, not for durations.
Numbers in the export may use Indian digit grouping (18,26,85,240): commas are stripped.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import pandas as pd

UNITS = {"": 1.0, "%": 1.0, "cycle": 1.0, "inst": 1.0, "thread": 1.0, "warp": 1.0, "byte": 1.0,
         "ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0, "nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3,
         "second": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12}
SIMT = {"ffma": 2, "fadd": 1, "fmul": 1, "hfma": 4, "hadd": 2, "hmul": 2}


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
            if h in ("Kernel Name", "ID", "Process Name", "Host Name", "Context", "Stream", "Device"):
                rec[h] = v
            else:
                rec[h] = num(v) * UNITS.get(u.strip(), 1.0)  # rates (per_second etc.) left as exported
        out.append(rec)
    return pd.DataFrame(out)


def col(df: pd.DataFrame, *names: str) -> pd.Series:
    for n in names:
        if n in df:
            return df[n].fillna(0.0)
    return pd.Series(0.0, index=df.index)


def kernels(profile_dir: Path) -> pd.DataFrame:
    files = sorted(profile_dir.glob("ncu_raw*.csv"))
    if not files:
        raise FileNotFoundError(2, "no ncu_raw*.csv", str(profile_dir))
    df = pd.concat([load_raw(f) for f in files], ignore_index=True)

    tensor_cols = [c for c in df.columns if re.fullmatch(r"sm__ops_path_tensor_src_\w+\.sum", c)]
    tensor = df[tensor_cols].fillna(0.0).sum(axis=1) if tensor_cols else pd.Series(0.0, index=df.index)
    cycles = col(df, "sm__cycles_elapsed.avg")
    simt = sum(w * col(df, f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum.per_cycle_elapsed")
               for op, w in SIMT.items()) * cycles
    dram = col(df, "dram__bytes.sum")
    if not dram.any():
        dram = col(df, "dram__bytes_read.sum") + col(df, "dram__bytes_write.sum")
    dur = col(df, "gpu__time_duration.sum")
    flops = simt + tensor
    out = pd.DataFrame({
        "kernel": df["Kernel Name"].str.slice(0, 120),
        "duration_s": dur, "dram_bytes": dram, "simt_flops": simt, "tensor_flops": tensor, "flops": flops,
        "arithmetic_intensity": flops / dram.where(dram > 0),
        "achieved_tflops": flops / dur.where(dur > 0) / 1e12,
        "tensor_pipe_pct": col(df, "sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active",
                               "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
        "sm_sol_pct": col(df, "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "dram_sol_pct": col(df, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                            "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
    })
    out.to_csv(profile_dir / "ncu_kernels.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for d in sys.argv[1:]:
        k = kernels(Path(d))
        print(k.to_string(index=False, max_colwidth=50, float_format=lambda v: f"{v:.4g}"))
