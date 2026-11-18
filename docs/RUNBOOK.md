# RUNBOOK — evaluation and profiling (after the coding phase)

All code is written and smoke-tested (`results/notes/smoke_summary.md`). This runbook is the
measurement half of the project: run it top to bottom. Every item gives the **command**, the
**time** it takes, where the **output** lands, and how you know it is **done**.

Scope: Project 1 (training optimisation) + Project 5 (data pipeline). Plans:
[study plan](plan/2026-10-18-project1-training-optimisation.md) ·
[coding-first plan](plan/2026-10-19-coding-first-variants.md) ·
[manual profiling](plan/2026-10-24-manual-profiling-guides.md) ·
[one stages suite, speedup per change](plan/2026-11-10-stages-suite-speedup.md).

**Timing vs profiling.** This runbook produces the *timing*: the `stages` suite runs every stage 5 times, and
`analysis.tables` turns that into each change's speedup.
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

### On a new machine (once)

Results are kept per machine: `uv run python -m hpc.machine --describe` prints this machine's id (`<gpu>_<cpu>`,
e.g. `rtx4060-laptop_ultra9-185h`) and the other machines that have results in the repo. Every machine has its own
`results/raw/<machine>/`, `results/machine/<machine>/`, `results/summary/<machine>/`, `results/profiles/<machine>/`
and `results/figures/<machine>/`. `hpc.bench` skips only the runs measured **on this machine**, and `analysis.tables`,
`query_results` and `capture.bat` compare only this machine's runs (`--machine <id>` reads another machine's).

1. Do steps 1-2 above, then `uv run python -m hpc.env --check` (smoke tests).
2. `uv run python -m hpc.env --record-reference` (on AC, idle, Best performance): the pre-flight reference for this
   machine. Until it exists the gate fails with `no reference recorded for machine <id>`.
3. Measure this machine's ceilings (`% peak` stays blank until then): `uv run python -m tools.mb_roofline`,
   `tools.mb_pcie`, `tools.mb_cpu_threads` (section 1.3).
4. Time the stages from section 3. Nothing is skipped because another machine already measured it.

`HPC_MACHINE=<id>` overrides the id, for example to tell two identical laptops apart.

---

## 1. Finish the baseline (Step 1) — ~1.5 h attended + ~2 h unattended

Already measured (do not redo): baseline throughput + stall ladder (`results/raw/<machine>/step1_*.csv`),
torch.profiler + HTA (`results/profiles/<machine>/baseline/*/torch/`), padding stats (`results/raw/<machine>/padding.csv`,
`padding_lengths.csv`; regenerate with `uv run python -m tools.mb_padding`).

| # | What | Command | Time | Output |
|---|---|---|---|---|
| 1.1 | Baseline profile, ResNet-50 (nsys, ncu top-3, RAMMap standby screenshot, py-spy) | `tools\capture.bat -Stage baseline -Tool nsys`, then `-Tool ncu`, `-Tool pyspy`; [GUIDE_resnet50.md](GUIDE_resnet50.md) §4, §5, §7a, §8 | ~20 min | `results/profiles/<machine>/baseline/resnet50/<tool>/<stamp>/` |
| 1.2 | Same for BERT (nsys, ncu top-3) | `tools\capture.bat -Model bert -Stage baseline -Tool nsys`, then `-Tool ncu`; [GUIDE_bert.md](GUIDE_bert.md) §4, §5 | ~10 min | `results/profiles/<machine>/baseline/bert/...` |
| 1.3 | CPU multithreading: thread-scaling curve + Amdahl fit | `uv run python -m tools.mb_cpu_threads` | ~15 min | `results/raw/<machine>/cpu_threads.csv`, `ceilings.json` |
| 1.4 | Max batch per precision (memory efficiency) | see block below | ~15 min | `results/raw/<machine>/max_batch.csv` |
| 1.5 | Convergence references (unattended) | see block below | ~2 h | `results/raw/<machine>/converge.csv` |
| 1.6 | Cold-cache run (stall ladder S3), **elevated window** | `tools\capture.bat -Stage baseline -Tool cold -RamMap "D:\Software\RAMMap\RAMMap.exe"` ([GUIDE_resnet50.md](GUIDE_resnet50.md) §7b) | ~15 min | `results/raw/<machine>/step1_cold.csv`; pointer `results/profiles/<machine>/baseline/resnet50/cold/<stamp>/notes.md` |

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

## 2. Calibrate (before timing stage 1a and stage 4b in §3) — ~40 min

These two choices fix stages that have not been measured yet, so editing them is allowed. Do 2.1 before
timing `stage1a_workers` and 2.2 before `stage4b_compile`: every later stage inherits them, so changing one afterwards
changes the config hash of every stage below it, and the suite re-runs them all.

**2.1 DataLoader workers (sets `stage1a_workers`).** Supply curves for three pipelines:
```powershell
uv run python -m tools.mb_loader --config configs/resnet50/baseline.toml
uv run python -m tools.mb_loader --config configs/resnet50/stage2a_uint8_gpu.toml --skip-stall
uv run python -m tools.mb_loader --config configs/resnet50/stage2b_shards.toml --skip-stall
```
(~10 min each; `results/raw/<machine>/loader_supply.csv`, `loader_epoch_stall.csv`.) Run `uv run python -m tools.warm_cache`
first (mb_loader does not warm the cache) and keep the machine idle (the sweep is CPU-bound). Pick the
smallest worker count, in the efficient part of the curve, whose supply covers the GPU demand of every stage
that inherits it with a wide margin (≥ ~3×): the FP32 demand (~110 img/s) on the `baseline` and `stage2a` curves,
and the end-of-ladder demand (~450 img/s, `docs/HPC-Capstone-Runtime-Estimates.md`) on the `stage2b` curve. More
workers than that buy throughput nobody consumes (the GPU is the critical path). The first rule, "the
smallest count within ~5 % of its plateau", does not apply on this hybrid CPU (6 P + 8 E + 2 LP-E cores): the
2026-11-10 curve has no plateau up to 20 workers. That sweep kept **8** (reasons in
[QA_resnet50.md](QA_resnet50.md)). Put the count in `configs/resnet50/stage1a_workers.toml` (`num_workers = N`)
and note why. `uv run python -m analysis.plots data` draws the decision as `results/figures/<machine>/data_worker_choice.png` (+ `.md` with the numbers): supply ÷ GPU demand, parallel efficiency, gain per added worker and CPU ms per image against workers, chosen count shaded.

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

## 3. The stages suite: every stage, one at a time — ~10 min per stage (~3.5–4 h for all 21)

`configs/suites/stages.toml` holds every stage of both models in ladder order (ResNet baseline, 1a, 1b, 2a, 2b, 3a,
3b, 3c, 4a, 4b, 4c; BERT baseline, 2a, 3a, 3b, 3c, 4a, 4b, 4c, 5a, 5b). Each stage runs **5 times**, each a fresh
process that warms up to steady clocks and then times a 60 s window of ≥ 100 steps. A stage's speed is the median of
its 5 runs.
- **What one change bought** = its median ÷ the median of the stage its toml `inherits` (the "before"): `step x`.
- **Where it stands overall** = ÷ its model's baseline: `vs baseline`.
- The speed always comes from these runs, never from a profiled run (the profiler's overhead differs per stage).

First prove the optimised pipelines feed the model the same data (seconds, no benchmarking). It checks GPU
vs CPU normalisation, the shard and file splits, BERT padding/bucket token ids, and writes sample grids to
`results/figures/<machine>/checks/` to look at. **Exit code 0 is required** before the suite numbers mean anything.
Check 4 (BERT) loads SST-2 through pyarrow, so it fails while Smart App Control blocks pyarrow
([GUIDE_bert.md](GUIDE_bert.md) §8).
```powershell
uv run python -m tools.check_pipelines
```

**Stage by stage** (the order above; measure a stage's "before" before the stage itself):
```powershell
uv run python -m hpc.bench --suite stages --only resnet50/stage1a_workers     # 1. time it: 5 runs, ~10 min
uv run python -m analysis.tables --stage resnet50/stage1a_workers             # 2. what did it buy?
```
3. Profile it: [GUIDE_resnet50.md](GUIDE_resnet50.md) / [GUIDE_bert.md](GUIDE_bert.md) §2. The nsys capture's
   `notes.md` opens with the same speedup and the profile numbers next to the previous stage's.
4. Figures for its analysis PDF: `uv run python -m analysis.stage_figures resnet50/stage1a_workers` (the same 20
   figures for every stage: this stage and every stage it inherits, from `stages.csv`, the `*_cold.csv` runs,
   `loader_supply.csv`, `converge.csv`, `max_batch.csv`, `cpu_threads.csv`, `ceilings.json` and each stage's latest nsys capture; ~20 s; run it after
   step 3 so the new capture is included). Each stage keeps one colour in every PDF (baseline blue, 1a orange, 1b
   green, 2a purple, 2b amber, 3a pink, ...); hatched = copy hidden on a side stream or cold cache. Writes
   `results/figures/<machine>/stages_<model>_<stage>/` with `01_throughput.png` … `20_amdahl_cpu_threads.png` (list
   in the module docstring; 16-20 are the latency, batch-scaling, cost and Amdahl curves; `--price-per-hour X` adds
   money per epoch to `18_cost.png`; machine figures such as PCIe and thermal stay in `analysis.plots machine`) and `figures.md` (the numbers behind each figure, for the captions). **Done when** the figures
   render and `figures.md` matches `analysis.tables --stage`. A figure without inputs (e.g. cold cache for a stage
   never run cold, loader supply for BERT) is skipped with a message.
5. Next stage. Runs already in `results/raw/<machine>/stages.csv` are skipped, so `--only` runs just the new stage's 5 repeats.
   `--dry-run` shows what would run.

**Or all at once**, overnight: `uv run python -m hpc.bench --suite stages`. The 21 stages are interleaved round-robin
(r0 of every stage, then r1, …), which protects the before/after ratios best against slow drift. Then profile every
stage afterwards. If it's interrupted, re-run the same command: it resumes.

**Drift check** (stage by stage, a stage and its "before" are timed in different sessions). After the ResNet
baseline, compare it with Step 1's measurement of the same settings (~80 img/s):
```powershell
uv run python -m analysis.tables --stage resnet50/baseline
uv run python -m tools.query_results --suite step1_replay --config resnet50/r0_naive --summary
```
They should agree within ~2–3 %. If not, find out why before going on (power mode, background load, a cold file cache).
`analysis.tables --stage` flags a `step x` within twice the run-to-run CV as "within run-to-run noise": report those
as "no measurable change". It also writes the comparison to `results/summary/<machine>/stages_<model>_<stage>.md`.

**The whole table**: `uv run python -m analysis.tables` (suite `stages`; columns `previous`, `step x`,
`vs baseline`, `run_cv`; also writes `results/summary/<machine>/stages.md` and `stages.csv`). Every
`tools.query_results --suite ...` query is likewise saved as `results/summary/<machine>/query_<suite>[_<config>].md`.

Write the **"why ~1.8× and not 2×"** analysis from `stage3b_tf32` → `stage3c_bf16`: its `step x`, the per-phase times
(`uv run python -m tools.query_results --suite stages --config resnet50/stage3b resnet50/stage3c --cols samples_per_s fwd_ms_mean bwd_ms_mean opt_ms_mean --summary`),
and the GEMM/conv vs element-wise time shares from the `stage3c_bf16` nsys capture.

While Smart App Control is on, the compile stages (4b, 4c) and every BERT stage fail ([GUIDE_bert.md](GUIDE_bert.md)
§8). The suite records the failures and carries on; once it's off, the same command runs only what is missing.

**Done when**: 21 stages × 5 runs in `results/raw/<machine>/stages.csv`, `run_cv` ≤ ~3 % for every stage, the drift check
agrees, every stage profiled per the guides' §6, `results/notes/stages.md` written (per stage: its `step x` and what the
profile shows) → commit, `git tag v1-stages`.

---

## 4. Data × compute matrix — ~1 h unattended

The matrix runs each loader level (naive = baseline, tuned = stage 1b, full = stage 2b) under each compute level (FP32,
stage 4a's BF16 + NHWC, stage 4c's everything), plus the GPU's demand at the two faster compute levels. It shows the
bottleneck moving: faster compute only pays once the loader keeps up.
```powershell
uv run python -m hpc.bench --suite final_matrix          # 11 configs x 3 repeats
uv run python -m analysis.tables --suite final_matrix
```
**Done when**: 33 runs in `results/raw/<machine>/final_matrix.csv`, `run_cv` ≤ ~3 % → commit.

---

## 5. Final: "after" profiles, convergence, figures — ~1.5 h attended + ~2 h unattended

The **"after" profiles**: `tools\capture.bat -Stage final -Tool nsys` / `-Tool ncu` (and `-Model bert`), the same
captures and screenshots as the baseline ([GUIDE_resnet50.md](GUIDE_resnet50.md) and [GUIDE_bert.md](GUIDE_bert.md),
§4–§5; use ncu's *Add Baseline* for kernels). The whole-ladder before/after:
`tools\capture.bat -Stage final -Tool compare -Against baseline`. Then:
```powershell
uv run python -m hpc.train --config configs/resnet50/final.toml --mode converge --epochs 5 --seed 0
uv run python -m hpc.train --config configs/resnet50/final.toml --mode converge --epochs 5 --seed 1
uv run python -m hpc.train --config configs/bert/final.toml --mode converge --epochs 3 --seed 0
uv run python -m hpc.train --config configs/bert/final.toml --mode converge --epochs 3 --seed 1
uv run python -m analysis.tables                   # every stage: step x and vs baseline, per model
uv run python -m analysis.plots
```
**Done when**: every figure in `results/figures/<machine>/` renders and has been looked at, final accuracy is
within ±1 pp of the baseline reference, `results/notes/final.md` written → commit, `git tag v2-final`.

---

## 6. Profile any stage, any time

`tools\capture.bat [-Model bert] -Stage <any config in configs/<model>/> -Tool nsys|ncu|pyspy|recompiles`, then the
GUI steps of [GUIDE_resnet50.md](GUIDE_resnet50.md) or [GUIDE_bert.md](GUIDE_bert.md) §4–§5. Every capture gets its
own time-stamped folder (`results/profiles/<machine>/<stage>/<model>/<tool>/<stamp>/`) with `notes.md`, so repeat as often as
needed. `-DryRun` shows the commands without running them. `tools\capture.bat -Stage <stage> -Tool compare` re-prints a
capture's "Before -> after" (e.g. once its suite runs have finished) and saves it as `compare.md` in that capture's
folder (`compare_vs_<stage>.md` with `-Against`). For an extra timed run of one stage outside a
suite: `uv run python -m hpc.train --config configs/resnet50/final.toml --mode bench --suite variants --repeat 0`.

## 7. Switching scope

- **Project 1 only**: edit `configs/resnet50/stage3a_nosync.toml` → `inherits = "stage1b_prefetch.toml"`, and
  remove `stage2a_uint8_gpu` / `stage2b_shards` from `configs/suites/stages.toml` (and BERT's `stage2a_pretokenized` only
  if 3a is re-pointed too). Everything else is unchanged.
- **Project 5 only**: time only stages 0–2 in §3 (`--only resnet50/baseline resnet50/stage1 resnet50/stage2
  bert/baseline bert/stage2`), then §4 (`final_matrix`); the compute stages become optional.

## 8. Time budget

| Section | Attended | Unattended |
|---|---|---|
| 1 Baseline (without its profiles) | ~45 min | ~2 h (convergence) |
| 2 Calibrate | ~40 min | — |
| 3 Stages suite (21 stages × 5 runs; ~10 min per stage) | ~30 min | ~3.5–4 h (overnight, or ~10 min per stage while profiling) |
| 4 Data × compute matrix | ~5 min | ~1 h |
| 5 Final (without its profiles) | ~45 min | ~2 h (convergence) |
| Profiling, all stages (the two guides) | ~2–2.5 h | — |
| **Total** | **~5 h** | **~9 h** (fits in 2 nights) |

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
