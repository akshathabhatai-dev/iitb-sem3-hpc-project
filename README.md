# Training-performance optimisation on an 8 GB laptop GPU

HPC for AI/ML capstone — **Project 1** (DL training optimisation) with **Project 5**
(data pipeline) as the first optimisation axis. Plan: [docs/plan/2026-10-18-project1-training-optimisation.md](docs/plan/2026-10-18-project1-training-optimisation.md).

Workloads: ResNet-50 (timm `resnet50.a1_in1k`) fine-tuned on Food-101, and BERT-base-uncased on SST-2.
Every optimisation is a config file whose diff from its parent *is* the optimisation (`configs/`).
`configs/<model>/baseline.toml` (naive) and `configs/<model>/final.toml` (all optimisations) are the named
variants to profile and compare. **How to run the evaluation: [docs/RUNBOOK.md](docs/RUNBOOK.md).**

## Setup (Windows 11, NVIDIA GPU)

```powershell
winget install --id=astral-sh.uv -e          # once
uv sync --frozen                             # exact locked env: Python 3.12, torch 2.14.1+cu130, triton-windows 3.8
uv run python -I tools/prepare_data.py       # Food-101 (~5 GB), SST-2, model weights -> data/ (git-ignored)
uv run python -m tools.build_shards          # pre-resized WebDataset shards (one-off, ~12 min)
uv run python -m hpc.env --check             # smoke tests -> results/machine/smoke.json
```

Without uv: `uv export --frozen > requirements.lock` and `pip install -r requirements.lock` into any Python 3.12 env (e.g. conda).

Benchmark prerequisites (the harness refuses to run otherwise):
AC power; Windows *Power mode = Best performance*; reference recorded once with
`uv run python -m hpc.env --record-reference`; NVIDIA Control Panel *CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback*.
Profiling additionally needs Nsight Systems/Compute and GPU performance counters enabled for all users.

## Running

| What | Command |
|---|---|
| Machine model (roofline, PCIe, decode, thermal, CPU threads) | `uv run python -m tools.mb_roofline` · `tools.mb_pcie` · `tools.mb_decode` · `tools.mb_thermal` · `tools.mb_cpu_threads` |
| One benchmark run | `uv run python -m hpc.train --config configs/resnet50/r0_naive.toml --mode bench --suite adhoc` |
| A suite (interleaved repeats, resumable) | `uv run python -m hpc.bench --suite step1_baseline` |
| Convergence run | `uv run python -m hpc.train --config configs/resnet50/r0_naive.toml --mode converge --epochs 5` |
| Max batch per precision | `uv run python -m tools.max_batch --config configs/resnet50/base.toml --precision fp32_ieee` |
| Profile a variant (bench/torch/nsys/ncu/pyspy/all) | `uv run python -m tools.profile --model resnet50 --variant final --tool nsys` |
| Compare two variants | `uv run python -m analysis.compare --model resnet50 --a baseline --b final` |
| Pipeline correctness checks | `uv run python -m tools.check_pipelines` |
| Smoke-test every config | `uv run python -m tools.smoke_configs` |
| Cold-cache run (admin) | `.\tools\cold_cache_run.ps1 -Config <cfg> -RamMap <path to RAMMap64.exe>` |

## Measurement protocol

Fresh process per run; warmup until SM clock and temperature plateau (≥ 45 s; the Step 0 thermal run found the GPU
power-capped from ~10 s, with no thermal decay); timed window ≥ 60 s and ≥ 100 steps;
CUDA-event phase timing read back after the window (no per-step syncs added); 5 interleaved repeats for headline
numbers; every row records git SHA, config hash, versions, pre-flight state and a telemetry summary.

## Layout

```
hpc/        harness: env (pre-flight, smoke tests), telemetry, timing, precision, models, data/, train, bench
tools/      microbenchmarks, data preparation, profile.py (one command for every profiler), checks
configs/    baseline/final variants + one TOML per ladder rung (inherits its parent); overlays/ hold
            compute-only settings for "a.toml + b.toml" compositions; suites/ list what runs together
results/    raw/ CSVs (committed), machine/ ceilings + smoke results, profiles/ (large traces git-ignored)
docs/       project analysis, runtime estimates, approved plans (docs/plan/)
```
