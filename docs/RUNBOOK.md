# RUNBOOK — evaluation and profiling (after the coding phase)

All code is written and smoke-tested (`results/notes/smoke_summary.md`). This runbook is the
measurement half of the project: run it top to bottom. Every item gives the **command**, the
**time** it takes, where the **output** lands, and how you know it is **done**.

Scope: Project 1 (training optimisation) + Project 5 (data pipeline). Plans:
[study plan](plan/2026-10-18-project1-training-optimisation.md) ·
[coding-first plan](plan/2026-10-19-coding-first-variants.md).

**Conventions**
- Run everything from the repo root in PowerShell. If `uv` is not on PATH yet, use
  `& "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"`.
- One experiment at a time: nothing else heavy on the laptop while a measurement runs (the
  input pipeline is CPU-bound, and CPU load also steals GPU power via Dynamic Boost).
- Never pass `--force` for real measurements: it skips the pre-flight gate and the numbers
  are not valid data.
- Suites are resumable: re-running the same `hpc.bench --suite X` skips finished runs.
- After each section, commit the CSVs and notes (`git add results docs; git commit`).
  Large traces are git-ignored automatically.

---

## 0. Pre-flight (every session, 2 min)

1. Laptop on **AC**, Settings → System → Power → **Power mode = Best performance**.
2. One-time settings already done on this machine (re-check if the driver was updated):
   NVIDIA Control Panel (as admin) → Developer → *Manage GPU Performance Counters* → all users;
   Manage 3D settings → *CUDA - Sysmem Fallback Policy* → *Prefer No Sysmem Fallback*.
3. Check the gate:
   ```powershell
   uv run python -m hpc.env --preflight
   ```
   **Done when** `"preflight_failures": ""`. If it fails: plug in AC / fix the power mode.
   If the hardware or power settings changed, re-record with `uv run python -m hpc.env --record-reference`.

---

## 1. Finish the baseline (Step 1) — ~1.5 h attended + ~2 h unattended

Already measured (do not redo): baseline throughput + stall ladder (`results/raw/step1_*.csv`),
torch.profiler + HTA (`results/profiles/baseline/*/torch/`), padding stats (`results/raw/padding.csv`).

| # | What | Command | Time | Output |
|---|---|---|---|---|
| 1.1 | Full baseline profile, ResNet-50 (bench ×3, torch, nsys, ncu top-3, py-spy) | `uv run python -m tools.profile --model resnet50 --variant baseline --tool all` | ~30 min | `results/profiles/baseline/resnet50/<tool>/<stamp>/` |
| 1.2 | Same for BERT | `uv run python -m tools.profile --model bert --variant baseline --tool all` | ~25 min | `results/profiles/baseline/bert/...` |
| 1.3 | CPU multithreading: thread-scaling curve + Amdahl fit | `uv run python -m tools.mb_cpu_threads` | ~15 min | `results/raw/cpu_threads.csv`, `ceilings.json` |
| 1.4 | Max batch per precision (memory efficiency) | see block below | ~15 min | `results/raw/max_batch.csv` |
| 1.5 | Convergence references (unattended) | see block below | ~2 h | `results/raw/converge.csv` |
| 1.6 | Cold-cache run (stall ladder S3) — **elevated PowerShell** | `.\tools\cold_cache_run.ps1 -Config configs/resnet50/baseline.toml -RamMap <path>\RAMMap64.exe` | ~10 min | `results/raw/step1_cold.csv` |

```powershell
# 1.4 max batch (ResNet already has fp32_ieee; BERT already has fp32_ieee)
uv run python -m tools.max_batch --config configs/resnet50/baseline.toml --precision bf16
uv run python -m tools.max_batch --config configs/resnet50/baseline.toml --precision bf16 --channels-last
uv run python -m tools.max_batch --config configs/bert/baseline.toml --precision bf16

# 1.5 convergence references: start before leaving the laptop (nothing else may run)
uv run python -m hpc.train --config configs/resnet50/baseline.toml --mode converge --epochs 5; `
uv run python -m hpc.train --config configs/bert/baseline.toml --mode converge --epochs 3
```

**Check after 1.1/1.2**: `uv run python -m analysis.compare --model resnet50` shows the baseline column
with HTA idle %, top nsys kernels and kernel count. ncu: if it prints the `ERR_NVGPUCTRPERM` fix,
redo the Control Panel step in §0.

**Done when**: figures render (`uv run python -m analysis.plots machine step1 data final` — missing
inputs are skipped and named), `results/notes/step1_baseline.md` is written from
`results/notes/step1_progress.md` + the new numbers, then
```powershell
git add results docs; git commit -m "Step 1 baseline measured"; git tag v0-baseline
```

---

## 2. Calibrate (before measuring Steps 2–3) — ~40 min

These two choices fix stages that have not been measured yet, so editing them is allowed.

**2.1 DataLoader workers (sets `stage1a_workers`).** Supply curves for three pipelines:
```powershell
uv run python -m tools.mb_loader --config configs/resnet50/baseline.toml
uv run python -m tools.mb_loader --config configs/resnet50/stage2a_uint8_gpu.toml --skip-stall
uv run python -m tools.mb_loader --config configs/resnet50/stage2b_shards.toml --skip-stall
```
(~10 min each; `results/raw/loader_supply.csv`, `loader_epoch_stall.csv`.) Pick the **knee** of the
`baseline` curve: the smallest worker count within ~5 % of its plateau. Expect the knee near the
P-core count. Put it in `configs/resnet50/stage1a_workers.toml` (`num_workers = N`) and note why.

**2.2 Compile mode (sets `stage4b_compile`).** Default Inductor is the plan. Optional quick check of the
CUDA-graph mode against it (Windows' WDDM driver makes launch overhead expensive):
```powershell
uv run python -m hpc.train --config configs/resnet50/stage4b_compile.toml --mode bench --suite calibrate
uv run python -m hpc.train --config configs/resnet50/stage4b_compile.toml --mode bench --suite calibrate --set compute.compile=reduce-overhead
```
If reduce-overhead is clearly faster (>3 %) and stable, set `compile = "reduce-overhead"` in
`configs/resnet50/stage4b_compile.toml` (and the same check for `configs/bert/stage4b_compile.toml`).
Record the decision in the notes. Then commit.

---

## 3. Step 2 — data pipeline, proposal stages 1–2 (Project 5) — ~35 min unattended

```powershell
uv run python -m hpc.bench --suite step2_data
uv run python -m analysis.tables --suite step2_data --baseline resnet50/baseline
uv run python -m analysis.plots data
```
Optional spot profile where the timeline *is* the evidence (stream prefetcher overlapping H2D):
`uv run python -m tools.profile --model resnet50 --variant stage1b_prefetch --tool nsys`.

**Done when**: 7 configs × 3 repeats in `results/raw/step2_data.csv`, CV ≤ ~3 % (table column
`run_cv`), `results/notes/step2_data.md` written → commit, `git tag v1-data`.

---

## 4. Step 3 — compute, proposal stages 3–4 + BERT stage 5 (Project 1) — ~85 min unattended (first compiles included)

```powershell
uv run python -m hpc.bench --suite step3_compute
uv run python -m analysis.tables --suite step3_compute --baseline resnet50/stage2b_shards
```
Optional spot profiles: `--variant stage4a_channels_last --tool nsys` (NCHW↔NHWC transpose kernels gone),
`--variant stage4b_compile --tool nsys` (kernel count drops), BERT `--variant stage4c_fused_opt --tool nsys`.

Write the **"why ~1.8× and not 2×"** analysis from `stage3b_tf32` → `stage3c_bf16` (per-phase times in the
CSV + top kernels from the profiles), and the convergence spot check:
```powershell
uv run python -m hpc.train --config configs/resnet50/final.toml --mode converge --epochs 5 --seed 0
```
**Done when**: `results/notes/step3_compute.md` written → commit, `git tag v2-precision; git tag v3-layout; git tag v4-compile`.

---

## 5. Final campaign — overnight + ~1.5 h attended

```powershell
# overnight, in this order (~3.3 h total)
uv run python -m hpc.bench --suite final; uv run python -m hpc.bench --suite final_matrix
```
Next day:
```powershell
uv run python -m tools.profile --model resnet50 --variant final --tool all     # "after" profiles
uv run python -m tools.profile --model bert --variant final --tool all
uv run python -m hpc.train --config configs/resnet50/final.toml --mode converge --epochs 5 --seed 1
uv run python -m hpc.train --config configs/bert/final.toml --mode converge --epochs 3 --seed 0
uv run python -m hpc.train --config configs/bert/final.toml --mode converge --epochs 3 --seed 1
uv run python -m analysis.compare --model resnet50
uv run python -m analysis.compare --model bert
uv run python -m analysis.plots
```
**Done when**: every figure in `results/figures/` renders and has been looked at, final accuracy is
within ±1 pp of the baseline reference, `results/notes/final.md` written → commit, `git tag v5-final`.

---

## 6. Profile any variant, any time

Baseline and final are named variants. Any stage can be profiled too. Every call writes a new
time-stamped folder, so repeat as often as needed:
```powershell
uv run python -m tools.profile --model resnet50 --variant baseline --tool nsys
uv run python -m tools.profile --model resnet50 --variant final --tool torch --label rerun
uv run python -m tools.profile --model bert --variant final --tool ncu          # top-3 kernel families of the latest nsys run
uv run python -m tools.profile --model resnet50 --variant final --tool ncu --kernels "regex:implicit_gemm"
uv run python -m tools.profile --model resnet50 --variant stage2a_uint8_gpu --tool pyspy
uv run python -m tools.profile --model resnet50 --variant final --tool bench --repeats 5
uv run python -m analysis.compare --model resnet50 --a stage1a_workers --b final
```
Tools: `bench` (timed runs → `results/raw/variants.csv`), `torch` (Perfetto trace + HTA), `nsys`
(open `raw/nsys.nsys-rep` in the Nsight Systems GUI), `ncu` (one pass per kernel *family*, e.g.
`ampere_bf16_s1688gemm`, because autotuning and Triton change exact kernel names run to run; open
`raw/ncu_<i>.ncu-repz` in Nsight Compute; `uv run python -m analysis.ncu <folder>` gives per-kernel
arithmetic intensity, TFLOPS, tensor-pipe % and DRAM speed-of-light), `pyspy` (`flamegraph.svg` in a
browser; follows DataLoader workers), `all`. Expect ncu to take ~2 min per family.

## 7. Switching scope

- **Project 1 only**: edit `configs/resnet50/stage3a_nosync.toml` → `inherits = "stage1b_prefetch.toml"`,
  skip §3 and the stage 2a/2b rows. Everything else is unchanged.
- **Project 5 only**: run §1–§3 and `final_matrix`; the compute ladder (§4) becomes optional.

## 8. Time budget

| Section | Attended | Unattended |
|---|---|---|
| 1 Baseline | ~1.5 h | ~2 h (convergence) |
| 2 Calibrate | ~40 min | — |
| 3 Step 2 | ~15 min | ~35 min |
| 4 Step 3 | ~30 min | ~85 min + 75 min convergence |
| 5 Final | ~1.5 h | ~3.3 h + ~2 h convergence |
| **Total** | **~4.5 h** | **~11 h** (fits in 2–3 nights) |

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `Pre-flight failed: not on AC power` / power mode | Plug in; Power mode = Best performance (§0). |
| ncu prints the `ERR_NVGPUCTRPERM` fix | NVIDIA Control Panel as admin → Developer → Manage GPU Performance Counters → all users. |
| nsys/ncu: empty report, "No reports were generated", or `No module named 'torch'` in the log | The profiled app must run in the venv: `tools.profile` starts it via `tools/venv_exec.py` (the venv `python.exe` is a launcher, and Nsight drops its environment variable). Reproduce without the profiler: `& (uv run python -c "import psutil; print(psutil.Process().exe())") tools/venv_exec.py -m tools.profile_run --config <cfg> --steps 3 --warmup-s 10`. |
| ncu: `no kernel matched family ...` | That kernel family was not chosen this run (cuDNN/cuBLAS autotuning). The other families still ran; for a specific kernel pass `--kernels "regex:<name>"` (names are listed in `ncu_<i>.log`). |
| `torch.compile` errors after a driver/PyTorch change | Delete `%USERPROFILE%\.cache\hpc-train-opt\` (Inductor + Triton caches) and rerun. |
| CUDA out of memory | Batch sizes are fixed (ResNet 64, BERT 32) and fit; close other GPU apps (`nvidia-smi`). |
| A run is ~3x slower than its neighbours | Check the row's `power_limit_mean_w` / `cpu_pct_mean`: something else was using the CPU. Delete the row and re-run the suite (it resumes). |
| Network down | Fine: all data, weights and caches are local; runs are forced offline. |
| `analysis.plots` skips a figure | Its input CSV does not exist yet — the message names the missing file. |
