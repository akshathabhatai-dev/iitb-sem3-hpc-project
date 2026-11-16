---
name: profiling-capture
description: Use for profiling a stage or editing the profiling path - "profile", "nsys", "Nsight Systems", "ncu", "Nsight Compute", "kernel", "timeline", "py-spy", "flamegraph", "cold cache", "RAMMap", "recompiles", "capture" - and for any change to tools/capture.bat, tools/capture.ps1, tools/profile_run.py, tools/venv_exec.py, NVTX ranges in hpc/timing.py, or results/profiles/<machine>/.
---

# Profiling captures

Profiles give shares, counts, kernel names and screenshots, never speeds (speeds: suites, results-query skill).
Run a stage's capture only after its 5 runs in the `stages` suite (`hpc.bench --suite stages --only <model>/<stage>`). One capture at a time; the user runs them (they need the machine
idle and on AC). The step-by-step GUI walkthrough is `docs/GUIDE_resnet50.md` / `docs/GUIDE_bert.md`: point to the
section instead of restating it. Both: section 3 script, 4 nsys, 5 ncu, 6 what to capture per stage. ResNet: 7 RAMMap
and cold runs, 8 py-spy, 9 troubleshooting. BERT: 7 recompiles, 8 troubleshooting (Smart App Control).

Explaining what a capture shows (reading method, Amdahl / overlap ceilings, the symptom -> fix playbook, ncu SOL and
roofline, "busy is not working", each stage's concept): `docs/PROFILING_CONCEPTS.md`, distilled from the course notes
and cited by section (`P §19`, `L5 §8.2`). Answer from it first; open the PDFs only for what it lacks, then add that
concept to it. Each stage's questions, answers and numbers go into `docs/QA_resnet50.md` (BERT: a `docs/QA_bert.md`
in the same shape), appended under that stage's heading.

py-spy `flamegraph.svg` (the capture folder, not `raw\`): every frame's `<title>` reads `name (file:line) (N samples,
p%)` with inclusive counts, and the `<rect>` y attribute gives the depth (root at the top). Parse those to get shares
instead of eyeballing the graph.

## Commands

Always `tools\capture.bat ...` (works in cmd and PowerShell; the machine blocks `.ps1` files, the .bat passes
`-ExecutionPolicy Bypass`). Never `tools\capture.ps1` directly, never `uv run` for the profiled process.

| Tool | Command |
|---|---|
| nsys (20 steps after 45 s warmup) | `tools\capture.bat [-Model bert] -Stage <stage> -Tool nsys` |
| ncu, step 1: list top kernels of the latest nsys capture | `tools\capture.bat -Stage <stage> -Tool ncu` |
| ncu, step 2: one report per kernel stem | `tools\capture.bat -Stage <stage> -Tool ncu -Kernels stem1,stem2,stem3` |
| py-spy (ResNet; attaches after `-WarmupS`, for `-Seconds`) | `tools\capture.bat -Stage <stage> -Tool pyspy` |
| cold-cache benchmark (elevated window, ResNet only) | `tools\capture.bat -Stage <stage> -Tool cold -RamMap "<path>\RAMMap.exe"` |
| torch.compile recompile count (no profiler) | `tools\capture.bat -Model bert -Stage stage5a_dynamic_pad -Tool recompiles` |
| re-print numbers of a capture | `tools\capture.bat -Tool summary -Path <capture folder>` (or `-Stage` = its latest nsys) |
| Before -> after of a stage (no profiler; also saved as `compare.md` / `compare_vs_<stage>.md` in the latest nsys capture folder) | `tools\capture.bat -Stage <stage> -Tool compare [-Against <stage>]` |

Parameters (from the `param()` block of capture.ps1): `-Model resnet50|bert` (default resnet50), `-Stage` = file
stem in `configs\<model>\`, `-Tool nsys|ncu|pyspy|cold|recompiles|summary|compare` (required), `-Against` (compare), `-Kernels`, `-Steps`
(default 20; 3 for ncu), `-WarmupS` (default 45; 20 for ncu; use 60 for ncu / 120 for nsys on compile stages with a
cold cache), `-Seconds` (py-spy, 30), `-Repeats` (cold, 3), `-Suite` (cold; default `step1_cold` for baseline else
`step2_cold`), `-RamMap`, `-Path`, `-NoWarmCache`, `-Force` (skips pre-flight; notes.md marks it "NOT evidence"),
`-DryRun` (prints every command, runs nothing: use it to check an edit).

Kernel stems: letters, digits, `_` only; no tile sizes or layouts (`128x64`, `_nn`); for templates the op part
(`CUDAFunctor_add`); Triton kernels without the trailing number.

## Output

`results\profiles\<machine>\<stage>\<model>\<tool>\<yyyyMMdd-HHmm>\`: `raw\` (reports, git-ignored, Read-denied), Nsight CSV
exports (`nsys_*.csv`, `analyze_*.csv`, `ncu_details_<i>.csv`), `notes.md` (nsys: opens with "Before -> after" =
the `analysis.tables --stage` speedup + a profile table against the nearest ancestor stage with an nsys capture, via
the toml `inherits` chain; then numbers, top kernels, screenshot checklist, a `saw: TODO` the user fills in from the GUI), the user's `*.png`. Commit everything except `raw\`. Read
`notes.md`, not the exports. Exception, `-Tool cold`: a benchmark, so its rows stay in `results\raw\<machine>\<suite>.csv` and
`results\raw\<machine>\runs\<run_id>\` (`analysis.tables` and `query_results` read them there); its `cold\<stamp>\` folder has no `raw\`, only a
`notes.md` pointer (RAMMap command, status, run IDs, `analysis.tables` table, `query_results` summary), written even when a repeat fails.

## Launch path (why it is built this way)

capture.ps1 resolves the base interpreter (`psutil.Process().exe()` via uv) and runs
`<base python.exe> tools/venv_exec.py -m tools.profile_run --config configs/<model>/<stage>.toml --steps N --warmup-s S`.
The venv `python.exe` is a launcher (the profiler would see the launcher, and Nsight drops `__PYVENV_LAUNCHER__`);
venv_exec.py activates the venv on sys.path instead. profile_run.py checks pre-flight, warms up, then runs the
steps between `cudaProfilerStart/Stop` inside NVTX `profiled`, each step an NVTX `step` holding `load`, `h2d`,
`fwd`, `bwd`, `opt` (the summary code reads `:step`, `:load`, `:profiled`, `:fwd`, `:opt`, `:h2d`, so renaming a
range breaks it). nsys: `--capture-range=cudaProfilerApi`. ncu: `--profile-from-start off`, never an NVTX filter:
backward kernels run on the autograd thread, so a per-thread NVTX range skips them. bwd GPU time = step - fwd - opt - h2d (a range missing from `nvtx_gpu_proj_sum` had no GPU work: 0 ms; from stage 1b the copy is issued under `load` on a side stream, so there is no `h2d` row. `load`'s GPU work is not subtracted: it overlaps compute, and `step`'s projection counts the overlap once).

Exports read: nsys stats `cuda_gpu_kern_sum, cuda_gpu_mem_time_sum, cuda_gpu_mem_size_sum, cuda_api_sum, nvtx_sum,
nvtx_gpu_proj_sum, cuda_kern_exec_sum`; nsys analyze `cuda_api_sync, cuda_memcpy_async, gpu_gaps:gap=100,
gpu_time_util:threshold=101`; ncu `--page details --csv` (saved) and `--page raw --csv` (pipe metrics, not saved).

## Editing capture.ps1

- PowerShell 5.1 only: no `&&` / `||`, `??`, `?.`, ternary. `Import-Csv` of a one-row file needs `@(...)` to have
  `.Count`. Native-tool stderr is not an error (`$ErrorActionPreference = "Continue"`); check exit codes / files.
- ASCII only (5.1 reads the file as ANSI): build non-ASCII characters with `[char]0x....`.
- Keep it a thin wrapper around nsys / ncu / py-spy / RAMMap that reads Nsight's own CSV exports. Do not add Python
  code for anything Nsight shows directly.
- Verify with `-DryRun`, then run docs-sync (the guides show the commands the script runs).
