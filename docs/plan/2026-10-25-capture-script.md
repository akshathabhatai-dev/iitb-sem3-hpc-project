# Plan — One parameterised capture script instead of copy-paste snippets in the guides

## Context

The user follows `docs/GUIDE_resnet50.md` by pasting PowerShell snippets. That kept going wrong:
- a cmd.exe window instead of PowerShell;
- a stale `$OUT` (the report landed in nsys's temp folder);
- separate paste blocks for capture, export and numbers.

They asked for a shell/bat script with parameters instead. Facts checked on this machine:
- Windows PowerShell **5.1**.
- Execution policy is **Undefined** at user and machine scope, i.e. Restricted, so `.\x.ps1` would fail with
  "running scripts is disabled".
- Nsight Systems 2026.5.1 and Nsight Compute 2026.3.1 are installed; RAMMap is at `D:\Software\RAMMap\RAMMap.exe`.
- Only the baseline nsys capture exists so far (`results/profiles/baseline/resnet50/nsys/20261025-0938`); no ncu capture yet.

Every command the script runs was already tested this session, either by me or by the user (guide §4, §5, §7b, §8).
The script only strings them together, picks the folder, and prints and writes the numbers the user would otherwise compute
by hand. It doesn't re-add Python analysis: it reads Nsight's own CSV exports.

## Design

**Files**
- `tools/capture.ps1`: the logic (PowerShell 5.1 syntax: no `&&`, `??` or ternary; native stderr is never redirected).
- `tools/capture.bat`: the launcher, so it runs from cmd or PowerShell with no execution-policy change:
  `@powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0capture.ps1" %*`

**Usage** (from the repo root, in either shell)
```
tools\capture.bat -Stage baseline -Tool nsys
tools\capture.bat -Stage baseline -Tool ncu -Kernels wgrad_alg0_engine,CUDAFunctor_add,dgrad_engine,ampere_scudnn
tools\capture.bat -Stage baseline -Tool pyspy
tools\capture.bat -Stage baseline -Tool cold            # elevated window; a benchmark, writes results/raw/step1_cold.csv
tools\capture.bat -Tool summary -Path results\profiles\baseline\resnet50\nsys\20261025-0938
tools\capture.bat -Model bert -Stage stage3c_bf16 -Tool nsys
```

**Parameters**

| Parameter | Meaning |
|---|---|
| `-Model` | `resnet50` (default) or `bert` |
| `-Stage` | any config in `configs/<model>/`; required except for `summary` |
| `-Tool` | `nsys`, `ncu`, `pyspy`, `cold` or `summary` |
| `-Kernels` | ncu only; a comma list. It's split inside the script because `-File` passes `a,b` as one string |
| `-Steps` | profiled steps; default 20 for nsys, 3 for ncu |
| `-WarmupS` | warmup seconds; default 45 for nsys, 20 for ncu. For pyspy it's the delay before attaching (default 45) |
| `-Seconds` | py-spy recording length (default 30) |
| `-Repeats`, `-Suite` | cold only; default 3 repeats, suite `step1_cold` for `baseline` and `step2_cold` for other stages |
| `-RamMap` | path to RAMMap (default `D:\Software\RAMMap\RAMMap.exe`) |
| `-Path` | summary only: an existing capture folder |
| `-NoWarmCache` | skip the cache warm-up |
| `-Force` | dev only: passes `--force` (skips pre-flight); `notes.md` then says "forced: not evidence" |
| `-DryRun` | print every command without running anything |

**Common steps**
- Run from the repo root (`Push-Location`/`Pop-Location`).
- Find `uv`: on PATH, else the winget path from CLAUDE.md.
- Resolve `$PY`, `nsys` and `ncu` exactly as guide §2 does (`psutil.Process().exe()`, `hpc.env.find_tool`).
- Check that the config exists.
- Output folder: `results\profiles\<stage>\<model>\<tool>\<yyyyMMdd-HHmm>\raw\`, always created fresh. This fixes the stale-`$OUT` mistake.
- For ResNet nsys/ncu/pyspy, run `uv run python -m tools.warm_cache` first, so a cold file cache can't bias the capture.
  That's the fix from this morning, now automatic.

**Per tool**
- **nsys.** Runs the guide §4 commands unchanged:
  - `nsys profile …` with `--capture-range=cudaProfilerApi`;
  - `nsys stats` with the 7 reports;
  - `nsys analyze` with the 4 rules.

  If no report appears, it stops and points at troubleshooting (pre-flight, launcher). It deletes `raw\nsys.sqlite`, then
  prints the numbers:
  - kernels/step, GPU busy, load share, syncs/step;
  - H2D MB/step and ms/step;
  - GPU utilisation, gap count and mean;
  - GPU time per phase (fwd, opt, h2d, backward by subtraction) and per library (cuDNN conv, BatchNorm, cuBLAS);
  - the top-5 kernels.

  It writes `notes.md`: stage, date, commit (+ dirty flag), cache state, the exact command, the numbers table, the top-5
  kernels, a `saw: TODO` line and the screenshot checklist.
- **ncu.** Without `-Kernels`, it prints the top-5 kernel names from this stage's latest nsys capture, with the guide's
  regex rule, and stops. It can't safely pick stems itself: `vectorized_elementwise_kernel` alone would match every
  element-wise kernel.

  With `-Kernels`, for each one it runs the guide §5 command (`--profile-from-start off --kernel-name-base demangled …`)
  and exports the Details CSV. It then reads the Raw page for `pipe_tensor_cycles_active_v2` and `pipe_fma_cycles_active`
  (as tested earlier) and prints one row: matched kernel name, SM %, Memory %, tensor pipe %, FMA pipe %, achieved
  occupancy. If there's no report, it warns ("no kernel matched / ERR_NVGPUCTRPERM: see messages above") and continues.
  It writes `notes.md` with the same table.
- **pyspy.** The guide §8 attach procedure: start the target, wait `-WarmupS`, `py-spy record --pid … --subprocesses`,
  wait for the target to exit, write `notes.md`.
- **cold.** ResNet only. It refuses unless the window is elevated and RAMMap exists. For each repeat: `RAMMap -AcceptEula -Et`
  (`Start-Process -Wait`), sleep 5 s, `.venv\Scripts\python.exe -m hpc.train … --suite <suite> --repeat r --set
  run.cache_state=cold`. Then `analysis.tables --suite <suite>`. No profile folder: rows go to `results/raw/<suite>.csv`.
- **summary.** Recomputes and prints the nsys or ncu numbers for an existing folder, so any past capture can be re-read
  without pasting snippets.

## Step-by-step walkthroughs in the guides (user request)

The user wants the guide to read like the chat walkthrough that worked: numbered steps, each saying what to run, what the
terminal should show, what the numbers should be, and then exactly what to open, expand, look at and screenshot in each GUI.
The labels below are checked: the Nsight Systems rows from the user's screenshots of this capture, the Nsight Compute ones
from the `.section` files that ship with Nsight Compute 2026.3.1.

**New §2 "Per stage, start to finish"** (a checklist at the top):
pre-flight → nsys capture → check the printed numbers against §6 → GUI + 3 screenshots → `saw:` in notes.md →
ncu if §6 asks (list kernels → capture → GUI + screenshots) → next stage.

**§4 Nsight Systems, as steps**
1. *Run*: `tools\capture.bat -Stage <stage> -Tool nsys`. The terminal shows, in order:
   - the `warm_cache:` line;
   - `GPU 0: General Metrics for NVIDIA AD10x`;
   - `Capture range started/ended in the application`;
   - `Generated: …\raw\nsys.nsys-rep`;
   - the `PROCESSED` lines;
   - the script's numbers table and the `notes.md` path.
2. *Check the numbers* against the stage's §6 row. The baseline's expected values are listed (676 kernels/step, ~30 % load
   share, 3 syncs, 38.5 MB H2D, ~70 % utilisation, 19 gaps of ~266 ms).
3. *Open*: Nsight Systems → *File → Open* → the printed `raw\nsys.nsys-rep`.
4. *Rows to expand* (exact labels):
   - **CPU (22)**: leave collapsed. It's total CPU load.
   - **GPU (0000:01:00.0 – NVIDIA …) → GPU Metrics [10 kHz] ▸**. Keep *SMs Active* (≈0 in gaps), *Tensor Active*
     (0 in FP32), *PCIe RX Throughput* (spike per batch copy) and *DRAM Read/Write Bandwidth*.
   - **Processes (30) → [pid] python.exe → CUDA HW (0000:01:00.0 …)**: expand **Default stream 7** (kernels, memory,
     projected NVTX). Leave *[All Streams]*, the small streams and the memory rows.
   - **Threads (27) → the `python.exe` thread with the NVTX row** (main thread): *NVTX* (`profiled › step › load/h2d/fwd/bwd/opt`)
     and *CUDA API*. Collapse the others; the next `python.exe` thread is autograd.
5. *Zoom and screenshots* (Win + Shift + S, saved into the capture folder):
   - `timeline_2steps.png`: drag across two `step` ranges → right-click → *Zoom into Selection*;
   - the stage view from §6 (baseline: `load_gap.png`);
   - `kernels_top10.png`: *Events View → Stats System View → CUDA GPU Kernel Summary*.
6. *Write* the `saw:` line in notes.md and tick the screenshots. Check that the *warnings/messages* link only lists the
   expected admin and legacy-trace notes.

**§5 Nsight Compute, as steps**
1. *List kernels*: `tools\capture.bat -Stage <stage> -Tool ncu` with no `-Kernels` prints the top 5 from the stage's nsys
   capture. Pick stems with the regex table.
2. *Run*: `… -Tool ncu -Kernels a,b,c`, about 1 minute per kernel. The terminal shows `==PROF== Profiling "<name>"` per kernel,
   then the script's table (SM %, Memory %, Tensor %, FMA %, occupancy).
3. *Open*: Nsight Compute → *File → Open* → `raw\ncu_1.ncu-repz`, then pick the **Details** page.
4. *Sections to read* (exact labels), each with what it means and the baseline expectation:
   - **GPU Speed Of Light Throughput → GPU Throughput Chart**: the *Compute (SM)* vs *Memory* bars show which one limits
     the kernel.
   - **GPU Speed Of Light Roofline Chart (Overview)**, plus *Hierarchical Roofline Chart (Single Precision)* for FP32 or
     *(Tensor Core)* for TF32/BF16: hover the dot for arithmetic intensity and performance.
   - **Compute Workload Analysis → Pipe Utilization**: the **FMA** bar (~40 % in the baseline convolutions) vs **Tensor (All)**
     (0 in FP32).
   - **Memory Workload Analysis → Memory Chart**: DRAM traffic, which is high for `CUDAFunctor_add`.
   - **Occupancy**: *Theoretical* vs *Achieved Occupancy*.
   - The **Raw** page for exact metric names.
5. *Screenshots* per kernel: `sol_<i>.png`, `roofline_<i>.png`, `pipes_<i>.png`.
6. *Before/after* (later stages): open the baseline report → **Add Baseline** → open the new report.
7. *Write* the `saw:` line.

The §6 per-stage table, §7 (RAMMap) and §8 (py-spy) get the same treatment: run line, what the terminal shows, what to
look at. The BERT guide gets the same structure with its own expectations.

## Docs

- **`docs/GUIDE_resnet50.md`**
  - §2: open **any** terminal at the repo root, run pre-flight. The `$PY`/`$NSYS`/`$NCU`/`warm_cache` lines go (the script does them).
  - §3 (folder) folds into a short "what the script creates".
  - §4, §5, §7b and §8: each becomes the one `tools\capture.bat …` line, keeping all the explanations (what the files mean,
    GUI reading, caveats).
  - A collapsible "Commands the script runs" block under §4 and §5 keeps the raw `nsys`/`ncu` commands visible, for the viva
    and for debugging.
  - Troubleshooting: drop the `'$PY' is not recognized` row. Add "`running scripts is disabled` → use `tools\capture.bat`,
    not the `.ps1`".
- **`docs/GUIDE_bert.md`**: the same changes with `-Model bert`. CLAUDE.md requires the guides to stay in sync, and the commands are identical.
- **`docs/RUNBOOK.md`**: §1.6 cold run → `tools\capture.bat -Stage baseline -Tool cold`, plus the "profile any stage" line.
- **`README.md`**: the Running row for profiling.
- **`CLAUDE.md`**: the profiling bullet names `tools\capture.bat` as the way captures run. It still says not to add Python
  analysis of what Nsight shows.
- Save this plan verbatim to `docs/plan/2026-10-25-capture-script.md` and link it from CLAUDE.md.

## Verification

1. Parse check: `[System.Management.Automation.Language.Parser]::ParseFile('tools\capture.ps1', …)` reports no errors.
2. `-DryRun` for nsys, ncu (`-Kernels a,b` through the `.bat`, so the comma split is exercised), pyspy and cold, from
   **both** cmd and PowerShell. The printed commands must match the ones tested this session.
3. `tools\capture.bat -Tool summary -Path results\profiles\baseline\resnet50\nsys\20261025-0938` must reproduce the
   verified numbers: 676 kernels/step, ~69 % busy, 30 % load share, 3 syncs, 38.5 MB H2D, 19 gaps of ~266 ms, utilisation
   70.7 %, fwd 180 ms, convolutions 355 ms.
4. GPU run, only with the user's go-ahead and nothing else running (nsys-ui is open now). This is the guide's next real step,
   so its output is kept as evidence: `tools\capture.bat -Stage baseline -Tool ncu -Kernels
   wgrad_alg0_engine,CUDAFunctor_add,dgrad_engine,ampere_scudnn`. Expect tensor pipe 0 % on the three convolutions and
   `CUDAFunctor_add` memory-bound.
5. `cold`: dry-run only. It needs an elevated window, which I can't open; the first real run is the user's.
6. Read the rewritten guides top to bottom as a first-time user: every step names one command or one GUI action, every
   label matches the screenshots or the `.section` files, and every link and anchor resolves.
7. Commit only when asked.
