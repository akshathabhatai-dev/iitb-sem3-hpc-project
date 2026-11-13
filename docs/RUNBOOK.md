# RUNBOOK — evaluation and profiling (after the coding phase)

All code is written and smoke-tested (`results/notes/smoke_summary.md`). This runbook is the
measurement half of the project: run it top to bottom. Every item gives the **command**, the
**time** it takes, where the **output** lands, and how you know it is **done**.

Scope: Project 1 (training optimisation) + Project 5 (data pipeline). Plans:
[study plan](plan/2026-10-18-project1-training-optimisation.md) ·
[coding-first plan](plan/2026-10-19-coding-first-variants.md) ·
[manual profiling](plan/2026-10-24-manual-profiling-guides.md).

**Timing vs profiling.** This runbook produces the *timing*: the suites run every stage with repeats.
*Profiling* (the evidence for why a stage is faster) uses Nsight Systems, Nsight Compute, RAMMap and py-spy:
one `tools\capture.bat` command per capture, then the GUI, following [GUIDE_resnet50.md](GUIDE_resnet50.md) and
[GUIDE_bert.md](GUIDE_bert.md). Each section below says which captures belong to it.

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
torch.profiler + HTA (`results/profiles/baseline/*/torch/`), padding stats (`results/raw/padding.csv`,
`padding_lengths.csv`; regenerate with `uv run python -m tools.mb_padding`).

| # | What | Command | Time | Output |
|---|---|---|---|---|
| 1.1 | Baseline profile, ResNet-50 (nsys, ncu top-3, RAMMap standby screenshot, py-spy) | `tools\capture.bat -Stage baseline -Tool nsys`, then `-Tool ncu`, `-Tool pyspy`; [GUIDE_resnet50.md](GUIDE_resnet50.md) §4, §5, §7a, §8 | ~20 min | `results/profiles/baseline/resnet50/<tool>/<stamp>/` |
| 1.2 | Same for BERT (nsys, ncu top-3) | `tools\capture.bat -Model bert -Stage baseline -Tool nsys`, then `-Tool ncu`; [GUIDE_bert.md](GUIDE_bert.md) §4, §5 | ~10 min | `results/profiles/baseline/bert/...` |
| 1.3 | CPU multithreading: thread-scaling curve + Amdahl fit | `uv run python -m tools.mb_cpu_threads` | ~15 min | `results/raw/cpu_threads.csv`, `ceilings.json` |
| 1.4 | Max batch per precision (memory efficiency) | see block below | ~15 min | `results/raw/max_batch.csv` |
| 1.5 | Convergence references (unattended) | see block below | ~2 h | `results/raw/converge.csv` |
| 1.6 | Cold-cache run (stall ladder S3), **elevated window** | `tools\capture.bat -Stage baseline -Tool cold -RamMap "D:\Software\RAMMap\RAMMap.exe"` ([GUIDE_resnet50.md](GUIDE_resnet50.md) §7b) | ~15 min | `results/raw/step1_cold.csv`; pointer `results/profiles/baseline/resnet50/cold/<stamp>/notes.md` |

```powershell
# 1.4 max batch (ResNet already has fp32_ieee; BERT already has fp32_ieee)
uv run python -m tools.max_batch --config configs/resnet50/baseline.toml --precision bf16
uv run python -m tools.max_batch --config configs/resnet50/baseline.toml --precision bf16 --channels-last
uv run python -m tools.max_batch --config configs/bert/baseline.toml --precision bf16

# 1.5 convergence references: start before leaving the laptop (nothing else may run)
uv run python -m hpc.train --config configs/resnet50/baseline.toml --mode converge --epochs 5; `
uv run python -m hpc.train --config configs/bert/baseline.toml --mode converge --epochs 3
```

**Check after 1.1/1.2**: each capture folder has its screenshots, `nsys_*.csv` / `ncu_details_*.csv` and a
`notes.md` with the numbers the guide's §6 asks for (load share, GPU busy %, kernels/step, syncs/step, top-3
kernels, tensor pipe %). If ncu prints `ERR_NVGPUCTRPERM`, redo the Control Panel step in §0.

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

First prove the optimised pipelines feed the model the same data (seconds, no benchmarking). It checks GPU
vs CPU normalisation, the shard and file splits, BERT padding/bucket token ids, and writes sample grids to
`results/figures/checks/` to look at. **Exit code 0 is required** before the suite numbers mean anything.
Check 4 (BERT) loads SST-2 through pyarrow, so it fails while Smart App Control blocks pyarrow
([GUIDE_bert.md](GUIDE_bert.md) §8).
```powershell
uv run python -m tools.check_pipelines
```
Then the suite:
```powershell
uv run python -m hpc.bench --suite step2_data
uv run python -m analysis.tables --suite step2_data --baseline resnet50/baseline bert/baseline
uv run python -m analysis.plots data
```
Profiles for these stages (after the suite): [GUIDE_resnet50.md](GUIDE_resnet50.md) §6 rows `stage1a_workers` to
`stage2b_shards` (nsys; the 1b timeline showing H2D overlapping compute is the key evidence) and
[GUIDE_bert.md](GUIDE_bert.md) §6 row `stage2a_pretokenized`.

**Done when**: `tools.check_pipelines` passed and its sample grids were looked at, 7 configs × 3 repeats in
`results/raw/step2_data.csv`, CV ≤ ~3 % (table column `run_cv`), `results/notes/step2_data.md` written →
commit, `git tag v1-data`.

---

## 4. Step 3 — compute, proposal stages 3–4 + BERT stage 5 (Project 1) — ~85 min unattended (first compiles included)

```powershell
uv run python -m hpc.bench --suite step3_compute
uv run python -m analysis.tables --suite step3_compute --baseline resnet50/stage2b_shards bert/stage2a_pretokenized
```
Profiles for these stages (after the suite): the §6 rows `stage3a_nosync` to `stage4b_compile` in
[GUIDE_resnet50.md](GUIDE_resnet50.md), and `stage3a_nosync` to `stage5a_dynamic_pad` in [GUIDE_bert.md](GUIDE_bert.md):
syncs gone (3a), tensor pipe in ncu (3b/3c), transposes gone (4a), fused attention (BERT 4a), kernel count (4b),
fused optimizer (4c), recompiles (BERT 5a).

Write the **"why ~1.8× and not 2×"** analysis from `stage3b_tf32` → `stage3c_bf16` (per-phase times in the
CSV + the GEMM/conv vs element-wise time shares from the `stage3c_bf16` nsys kernel summary), and the convergence spot check:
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
Next day: the **"after" profiles**, `tools\capture.bat -Stage final -Tool nsys` / `-Tool ncu` (and `-Model bert`):
the same captures and screenshots as the baseline ([GUIDE_resnet50.md](GUIDE_resnet50.md) and
[GUIDE_bert.md](GUIDE_bert.md), §4–§5; use ncu's *Add Baseline* for the before/after comparison). Then:
```powershell
uv run python -m hpc.train --config configs/resnet50/final.toml --mode converge --epochs 5 --seed 1
uv run python -m hpc.train --config configs/bert/final.toml --mode converge --epochs 3 --seed 0
uv run python -m hpc.train --config configs/bert/final.toml --mode converge --epochs 3 --seed 1
uv run python -m analysis.tables --suite final --baseline resnet50/baseline bert/baseline   # baseline vs every stage, per model
uv run python -m analysis.plots
```
**Done when**: every figure in `results/figures/` renders and has been looked at, final accuracy is
within ±1 pp of the baseline reference, `results/notes/final.md` written → commit, `git tag v5-final`.

---

## 6. Profile any stage, any time

`tools\capture.bat [-Model bert] -Stage <any config in configs/<model>/> -Tool nsys|ncu|pyspy|recompiles`, then the
GUI steps of [GUIDE_resnet50.md](GUIDE_resnet50.md) or [GUIDE_bert.md](GUIDE_bert.md) §4–§5. Every capture gets its
own time-stamped folder (`results/profiles/<stage>/<model>/<tool>/<stamp>/`) with `notes.md`, so repeat as often as
needed. `-DryRun` shows the commands without running them. For an extra timed run of one stage outside a suite:
`uv run python -m hpc.train --config configs/resnet50/final.toml --mode bench --suite variants --repeat 0`.

## 7. Switching scope

- **Project 1 only**: edit `configs/resnet50/stage3a_nosync.toml` → `inherits = "stage1b_prefetch.toml"`,
  skip §3 and the stage 2a/2b rows. Everything else is unchanged.
- **Project 5 only**: run §1–§3 and `final_matrix`; the compute ladder (§4) becomes optional.

## 8. Time budget

| Section | Attended | Unattended |
|---|---|---|
| 1 Baseline (without its profiles) | ~45 min | ~2 h (convergence) |
| 2 Calibrate | ~40 min | — |
| 3 Step 2 | ~15 min | ~35 min |
| 4 Step 3 | ~30 min | ~85 min + 75 min convergence |
| 5 Final (without its profiles) | ~45 min | ~3.3 h + ~2 h convergence |
| Profiling, all stages (the two guides) | ~2–2.5 h | — |
| **Total** | **~5–5.5 h** | **~11 h** (fits in 2–3 nights) |

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `Pre-flight failed: not on AC power` / power mode | Plug in; Power mode = Best performance (§0). |
| ncu prints the `ERR_NVGPUCTRPERM` fix | NVIDIA Control Panel as admin → Developer → Manage GPU Performance Counters → all users. |
| `tools\capture.bat`: `ERROR: no report was written` | Pre-flight failed (see the row above) or the training crashed. Reproduce without a profiler: `uv run python -m tools.profile_run --config <cfg> --steps 3 --warmup-s 10`. |
| `tools\capture.bat -Tool ncu`: `WARNING: no report for '<stem>'` | The stem matched nothing (cuDNN autotuning or Triton changed the exact name). ncu prints the kernel names it saw: pick a shorter stem from that list (guide §5). |
| `running scripts is disabled on this system` | Run `tools\capture.bat`, not `tools\capture.ps1`. |
| `ImportError … pyarrow … An Application Control policy has blocked this file` (all BERT runs) or `InductorError: … DLL load failed while importing cuda_utils` (every `torch.compile` stage, both models) | Smart App Control blocks unsigned DLLs: pyarrow's, and the launcher Triton builds at run time. Only turning Smart App Control off fixes both; details in [GUIDE_bert.md](GUIDE_bert.md) §8. |
| `torch.compile` errors after a driver/PyTorch change | Delete `%USERPROFILE%\.cache\hpc-train-opt\` (Inductor + Triton caches) and rerun. |
| CUDA out of memory | Batch sizes are fixed (ResNet 64, BERT 32) and fit; close other GPU apps (`nvidia-smi`). |
| A run is ~3x slower than its neighbours | Check the row's `power_limit_mean_w` / `cpu_pct_mean`: something else was using the CPU. Delete the row and re-run the suite (it resumes). |
| Network down | Fine: all data, weights and caches are local; runs are forced offline. |
| `analysis.plots` skips a figure | Its input CSV does not exist yet — the message names the missing file. |
