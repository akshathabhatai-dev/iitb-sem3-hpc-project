"""Profile any variant with any tool, as many times as needed.

    uv run python -m tools.profile --model resnet50 --variant baseline --tool nsys
    uv run python -m tools.profile --model resnet50 --variant final --tool all
    uv run python -m tools.profile --model bert --variant stage3c_bf16 --tool torch --label after-fix

--variant is any config in configs/<model>/ (baseline, final, or a stage such as stage1b_prefetch).

Tools
    bench   N timed runs with the standard protocol -> rows in results/raw/variants.csv
    torch   torch.profiler trace (Perfetto) + top kernel/op tables + HTA idle/temporal breakdown
    nsys    Nsight Systems timeline of 20 steady-state steps + summary CSVs (nsys stats)
    ncu     Nsight Compute on the top-k kernels; picked automatically from this variant's latest
            nsys run unless --kernels is given. Never run untargeted (hours per ResNet step).
    pyspy   CPU flamegraph of the training process and its DataLoader workers
    all     bench, torch, nsys, ncu, pyspy in sequence

Every invocation writes a new folder, so repeated profiles never overwrite each other:
    results/profiles/<variant>/<model>/<tool>/<YYYYmmdd-HHMMSS>[-label]/   (+ run.json manifest)
Large binaries (*.nsys-rep, *.ncu-rep, torch traces) go to raw/ inside it and are git-ignored.

Profilers attach to the real interpreter: the uv venv's python.exe is a launcher that runs the
base interpreter as a child, so profiled commands start the base interpreter directly through
tools/venv_exec.py, which activates the venv itself (Nsight tools drop the launcher's
__PYVENV_LAUNCHER__ variable, so relying on it gives an app that dies on `import torch`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil

from hpc import RESULTS, ROOT
from hpc.config import config_hash, load
from hpc.env import find_tool, fingerprint, preflight

TOOLS = ("bench", "torch", "nsys", "ncu", "pyspy")


def direct_python() -> tuple[list[str], dict]:
    """Command prefix that runs a module in this venv WITHOUT the launcher process.

    Returns ([base python.exe, tools/venv_exec.py], env); append ["-m", module, ...].
    venv_exec.py activates the venv itself, so it works under nsys/ncu/py-spy, which do not
    reliably forward the venv launcher's environment variable.
    """
    return [psutil.Process().exe(), str(ROOT / "tools" / "venv_exec.py")], dict(os.environ)


def run(cmd: list[str], env: dict | None = None, log: Path | None = None) -> subprocess.CompletedProcess:
    print("  $ " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, errors="replace")
    if log:
        log.write_text(res.stdout + "\n--- stderr ---\n" + res.stderr, encoding="utf-8")
    if res.returncode != 0:
        tail = (res.stdout + res.stderr)[-2000:]
        print(tail)
    return res


def config_path(model: str, variant: str) -> str:
    if "+" in variant or variant.endswith(".toml"):
        return variant
    p = Path("configs") / model / f"{variant}.toml"
    if not (ROOT / p).exists():
        raise SystemExit(f"no config {p}")
    return p.as_posix()


def new_dir(variant: str, model: str, tool: str, label: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{label}" if label else "")
    safe_variant = re.sub(r"[^\w.-]+", "_", variant)
    out = RESULTS / "profiles" / safe_variant / model / tool / stamp
    (out / "raw").mkdir(parents=True, exist_ok=True)
    return out


def latest_dir(variant: str, model: str, tool: str) -> Path | None:
    """Most recent SUCCESSFUL run folder of this tool (run.json says ok)."""
    base = RESULTS / "profiles" / re.sub(r"[^\w.-]+", "_", variant) / model / tool
    runs = sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []
    good = [p for p in runs if (p / "run.json").exists() and json.loads((p / "run.json").read_text()).get("ok")]
    return good[-1] if good else None


def top_kernels(nsys_dir: Path, k: int) -> list[str]:
    files = list(nsys_dir.glob("*cuda_gpu_kern_sum*.csv"))
    if not files:
        return []
    with open(files[0], newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    time_col = next(c for c in rows[0] if c.startswith("Total Time"))
    rows.sort(key=lambda r: float(r[time_col]), reverse=True)
    return [r["Name"] for r in rows[:k]]


# ---------------------------------------------------------------- tools

def tool_bench(cfg: str, out: Path, args) -> bool:
    ok = True
    for r in range(args.repeats):
        cmd = [sys.executable, "-m", "hpc.train", "--config", cfg, "--mode", "bench", "--suite", "variants",
               "--repeat", str(r)] + (["--force"] if args.force else [])
        ok &= run(cmd, log=out / f"bench_r{r}.log").returncode == 0
    return ok


def tool_torch(cfg: str, out: Path, args) -> bool:
    py, env = direct_python()
    cmd = [*py, "-m", "tools.profile_run", "--config", cfg, "--torch-profiler", "--out", str(out),
           "--steps", "5", "--warmup-s", str(args.warmup_s)]
    return run(cmd, env, out / "torch.log").returncode == 0


def tool_nsys(cfg: str, out: Path, args) -> bool:
    nsys = find_tool("nsys")
    if not nsys:
        raise SystemExit("nsys not found: install Nsight Systems")
    py, env = direct_python()
    rep = out / "raw" / "nsys"
    # trace names are case-sensitive in Nsight Systems 2026.x ("cuDNN", not "cudnn")
    cmd = [nsys, "profile", "-t", "cuda,nvtx,cuDNN,cublas", "--capture-range=cudaProfilerApi",
           "--capture-range-end=stop", "--cuda-memory-usage=true", "--force-overwrite=true", "-o", str(rep)]
    if args.gpu_metrics:
        cmd.append("--gpu-metrics-devices=all")
    cmd += [*py, "-m", "tools.profile_run", "--config", cfg, "--steps", "20", "--warmup-s", str(args.warmup_s)]
    if run(cmd, env, out / "nsys_profile.log").returncode != 0:
        return False
    stats = [nsys, "stats", "--force-export=true", "--format", "csv", "--report",
             "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_sum",
             "--output", str(out / "nsys"), str(rep) + ".nsys-rep"]
    return run(stats, log=out / "nsys_stats.log").returncode == 0


def kernel_family(name: str) -> str:
    """Regex for a kernel's FAMILY, stable across runs of the same variant.

    Exact names are not stable for optimised variants: cuBLAS/cuDNN autotuning picks different
    tile/layout variants run to run (..._nn vs ..._tn) and Triton names carry per-compile
    hash/index suffixes. So: drop template args and parameters, Triton suffixes and GEMM layout
    suffixes, and cut GEMM/convolution kernel names after "gemm"/"fprop"/"dgrad"/"wgrad".
    """
    base = name.split("<", 1)[0].split("(", 1)[0].strip()
    base = re.sub(r"^void\s+", "", base)
    if re.search(r"(^|::)Kernel\d*$", base) and "<" in name:  # CUTLASS wrapper: identity is the template arg
        base = name.split("<", 1)[1].split(">", 1)[0].split(",", 1)[0].strip()
    base = re.sub(r"(_[0-9a-f]{6,})?(_\d+)*$", "", base)
    base = re.sub(r"_(nn|nt|tn|tt)$", "", base)
    for token in ("gemm", "fprop", "dgrad", "wgrad"):  # tile/stage/layout variants follow these
        if token in base.lower():
            base = base[: base.lower().index(token) + len(token)]
            break
    return re.escape(base)


def tool_ncu(cfg: str, out: Path, args) -> bool:
    ncu = find_tool("ncu")
    if not ncu:
        raise SystemExit("ncu not found: install Nsight Compute")
    if args.kernels:
        filters = [args.kernels.removeprefix("regex:")]
    else:
        src = latest_dir(args.variant, args.model, "nsys")
        names = top_kernels(src, args.top_k) if src else []
        if not names:
            print("ncu needs a kernel list: run --tool nsys for this variant first (successfully), or pass --kernels")
            return False
        filters = list(dict.fromkeys(kernel_family(n) for n in names))
        (out / "kernels.txt").write_text(f"from {src}\n" + "\n".join(f"{n}\n  -> {f}" for n, f in zip(names, filters)),
                                         encoding="utf-8")
    py, env = direct_python()
    produced = 0
    # one ncu pass per family (--launch-count is a TOTAL across a combined filter, so one busy
    # family could otherwise use up the whole budget)
    for i, family in enumerate(filters):
        rep = out / "raw" / f"ncu_{i}"
        cmd = [ncu, "--nvtx", "--nvtx-include", "profiled/", "--kernel-name-base", "demangled",
               "-k", f"regex:{family}", "--launch-count", str(args.launches_per_kernel), "--set", "full",
               "--target-processes", "all", "--force-overwrite", "-o", str(rep),
               *py, "-m", "tools.profile_run", "--config", cfg, "--steps", "3", "--warmup-s", "20"]
        res = run(cmd, env, out / f"ncu_{i}.log")
        if "ERR_NVGPUCTRPERM" in res.stdout + res.stderr:
            print("ncu cannot read GPU performance counters. Fix: NVIDIA Control Panel (run as administrator)"
                  " > Desktop > Enable Developer Settings; Developer > Manage GPU Performance Counters >"
                  " 'Allow access to the GPU performance counters to all users'.")
            return False
        reports = sorted((out / "raw").glob(f"ncu_{i}.ncu-rep*"))  # 2026.x writes compressed .ncu-repz
        if not reports:
            print(f"  no kernel matched family {family!r} (see ncu_{i}.log for the available names)")
            continue
        produced += 1
        for page in ("details", "raw"):
            r = subprocess.run([ncu, "--import", str(reports[0]), "--csv", "--page", page],
                               cwd=ROOT, capture_output=True, text=True, errors="replace")
            (out / f"ncu_{page}_{i}.csv").write_text(r.stdout, encoding="utf-8")
    return produced > 0


def tool_pyspy(cfg: str, out: Path, args) -> bool:
    pyspy = str(Path(sys.executable).parent / "py-spy.exe")
    py, env = direct_python()
    target = [*py, "-m", "tools.profile_run", "--config", cfg, "--warmup-s", str(args.pyspy_s + 30), "--steps", "1"]
    # Windows py-spy cannot combine --native with --subprocesses; the DataLoader workers matter more
    ok = run([pyspy, "record", "--subprocesses", "--rate", "100", "--duration", str(args.pyspy_s),
              "--format", "flamegraph", "-o", str(out / "flamegraph.svg"), "--", *target], env,
             out / "pyspy.log").returncode == 0
    ok &= run([pyspy, "record", "--subprocesses", "--rate", "100", "--duration", str(args.pyspy_s),
               "--format", "raw", "-o", str(out / "collapsed.txt"), "--", *target], env,
              out / "pyspy_raw.log").returncode == 0
    return ok


TOOL_FNS = {"bench": tool_bench, "torch": tool_torch, "nsys": tool_nsys, "ncu": tool_ncu, "pyspy": tool_pyspy}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=("resnet50", "bert"))
    ap.add_argument("--variant", required=True, help="config name in configs/<model>/ (baseline, final, a stage)")
    ap.add_argument("--tool", required=True, choices=(*TOOLS, "all"))
    ap.add_argument("--repeats", type=int, default=3, help="bench: number of timed runs")
    ap.add_argument("--label", default=None, help="suffix for the output folder name")
    ap.add_argument("--kernels", default=None, help='ncu: one kernel-name regex, e.g. "regex:implicit_gemm"')
    ap.add_argument("--top-k", type=int, default=3, help="ncu: kernel families taken from the latest nsys run")
    ap.add_argument("--launches-per-kernel", type=int, default=1, help="ncu: launches profiled per family")
    ap.add_argument("--warmup-s", type=int, default=45, help="warmup before the profiled steps")
    ap.add_argument("--pyspy-s", type=int, default=40, help="py-spy sampling duration")
    ap.add_argument("--gpu-metrics", action="store_true", help="nsys: also sample GPU metrics")
    ap.add_argument("--force", action="store_true", help="skip the pre-flight gate (dev only; not valid data)")
    args = ap.parse_args()

    cfg = config_path(args.model, args.variant)
    pre = preflight(strict=not args.force)
    fp = fingerprint()
    tools = TOOLS if args.tool == "all" else (args.tool,)
    status = {}
    for tool in tools:
        out = new_dir(args.variant, args.model, tool, args.label)
        print(f"[{tool}] {args.model}/{args.variant} -> {out.relative_to(ROOT)}", flush=True)
        manifest = {"model": args.model, "variant": args.variant, "config": cfg, "config_hash": config_hash(load(cfg)),
                    "tool": tool, "started": datetime.now().isoformat(timespec="seconds"),
                    "argv": sys.argv, "fingerprint": fp, "preflight": pre, "forced": args.force}
        ok = TOOL_FNS[tool](cfg, out, args)
        manifest.update(finished=datetime.now().isoformat(timespec="seconds"), ok=ok)
        (out / "run.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        status[tool] = ok
        print(f"[{tool}] {'ok' if ok else 'FAILED'}", flush=True)
    if not all(status.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
