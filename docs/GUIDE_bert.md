# Profiling guide — BERT

How to profile every BERT stage by hand with **Nsight Systems** (timeline) and **Nsight Compute** (one kernel
in depth). ResNet-50 has its own guide: [GUIDE_resnet50.md](GUIDE_resnet50.md).

The two halves of the evaluation:
- **Timing** = the suites (`uv run python -m hpc.bench --suite …`, see [RUNBOOK.md](RUNBOOK.md)). They run
  every stage several times under the thermal protocol and give sequences/s, useful tokens/s, step time and speedups.
- **Evidence** = this guide. It shows *why* a stage is faster: timelines, kernel names, counts and shares.

> **Never quote speed from a profiled run.** Nsight Systems slows the run down, and Nsight Compute locks the
> clocks and replays kernels. Take throughput, step time and speedups from the suite CSVs. Take shares, counts,
> kernel names and screenshots from here.

**No RAMMap or py-spy for BERT.** SST-2 is a few MB, so it is always in the file cache: there is no cold-disk case
to measure. The loader is ~1 % of a step (Step 1), so a Python flamegraph of it would explain nothing. BERT's waste
is padding and small GPU ops, and both show up in Nsight.

> **Status 2026-10-24: BERT doesn't start on this laptop, and no `torch.compile` stage runs for either model.**
> Smart App Control (Windows Security) is **On** and blocks unsigned DLLs:
> - pyarrow's `arrow_acero.dll` and `parquet.dll`. `datasets` needs them, so every BERT config fails with
>   *ImportError … An Application Control policy has blocked this file*.
> - Triton's launcher `cuda_utils.cp312-win_amd64.pyd`, which Triton builds at run time in
>   `%USERPROFILE%\.cache\hpc-train-opt\triton\`. Every compile stage (4b, 4c, final, and the compiled matrix cells)
>   fails with *InductorError: ImportError: DLL load failed while importing cuda_utils*.
>
> This affects the suites too, not only profiling. See [§8](#8-troubleshooting) before starting.

Contents: [1 Once per machine](#1-once-per-machine) · [2 Every session](#2-every-session) ·
[3 A folder per capture](#3-a-folder-per-capture) · [4 Nsight Systems](#4-nsight-systems--the-timeline) ·
[5 Nsight Compute](#5-nsight-compute--one-kernel-in-depth) · [6 What to capture per stage](#6-what-to-capture-for-each-stage) ·
[7 Counting recompiles (stage 5a)](#7-counting-recompiles-stage-5a) · [8 Troubleshooting](#8-troubleshooting) ·
[Appendix](#appendix-what-replaced-the-old-python-tools)

---

## 1. Once per machine

| What | How |
|---|---|
| Nsight Systems + Nsight Compute | Installed on this laptop: Nsight Systems 2026.5.1, Nsight Compute 2026.3.1 (`C:\Program Files\NVIDIA Corporation\`). |
| GPU performance counters (needed by Nsight Compute) | NVIDIA Control Panel, **run as administrator** → Desktop → *Enable Developer Settings*; Developer → *Manage GPU Performance Counters* → *Allow access to the GPU performance counters to all users*. |

## 2. Every session

Laptop on **AC**, Windows *Power mode = Best performance*, **nothing else running**. Open PowerShell at the repo
root and paste this once per window:

```powershell
uv run python -m hpc.env --preflight          # want: "preflight_failures": ""
$PY   = uv run python -c "import psutil; print(psutil.Process().exe())"        # the base python.exe
$NSYS = uv run python -c "from hpc.env import find_tool; print(find_tool('nsys'))"
$NCU  = uv run python -c "from hpc.env import find_tool; print(find_tool('ncu'))"
```

**Why `$PY tools/venv_exec.py`, and never `uv run` under a profiler.** The venv's `python.exe` is only a
launcher that starts the real interpreter as a child process. A profiler would then see the launcher.
Nsight also drops the environment variable the launcher relies on, so the child dies on `import torch`
and the report comes out empty. `$PY` is the real interpreter, and `tools/venv_exec.py` activates the venv
itself. The program the profilers launch is always `tools/profile_run.py`. It warms up (compile, clocks), then runs a
fixed number of steps between `cudaProfilerStart` and `cudaProfilerStop`.
It **refuses to start when the pre-flight gate fails** (battery, wrong power mode): on battery the
timeline itself changes (in a test, the loader's share of a ResNet step went from 27 % to 47 %).
`--force` skips the gate for trying commands out only; such captures are not evidence. Each step is an NVTX range `step`
containing `load / h2d / fwd / bwd / opt`.

**Order for each stage:**
1. The stage's suite has already run. Timing comes first, and for the compile stages (4b onwards) the suite also leaves
   the compiled kernels in the Inductor cache.
2. Nsight Systems.
3. Nsight Compute if [§6](#6-what-to-capture-for-each-stage) asks for it.

Run one profiler at a time.

## 3. A folder per capture

```powershell
$STAGE = "baseline"     # baseline, stage2a_pretokenized, stage3a_nosync, ... stage5a_dynamic_pad, final  (final = stage5b_buckets)
$TOOL  = "nsys"         # nsys | ncu
$CFG   = "configs/bert/$STAGE.toml"
$OUT   = "results\profiles\$STAGE\bert\$TOOL\$(Get-Date -Format yyyyMMdd-HHmm)"
New-Item -ItemType Directory -Force "$OUT\raw" | Out-Null
git rev-parse --short HEAD                       # goes into notes.md
```

| In `$OUT` | Commit? |
|---|---|
| `raw\` with the reports (`.nsys-rep`, `.ncu-repz`, `.sqlite`) | **no** (git-ignored; large) |
| `*.png` screenshots, named by what they show (`timeline_2steps.png`, `kernels_top10.png`) | yes |
| `*.csv` exported numbers | yes |
| `notes.md` (template below) | yes |

```markdown
# <stage> · bert · <tool> · <date>
- commit: <git rev-parse --short HEAD>
- command: <the command you ran>
- saw: <one or two sentences>
- numbers: <the "record" items from §6>
```

## 4. Nsight Systems — the timeline

About 2 minutes per stage: 45 s of warmup, 20 profiled steps, then the export.

### Capture

```powershell
& $NSYS profile -t cuda,nvtx,cuDNN,cublas --capture-range=cudaProfilerApi --capture-range-end=stop `
    --cuda-memory-usage=true --gpu-metrics-devices=all --force-overwrite=true -o "$OUT\raw\nsys" `
    $PY tools/venv_exec.py -m tools.profile_run --config $CFG --steps 20 --warmup-s 45
& $NSYS stats --force-export=true --format csv `
    --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_sum `
    --output "$OUT\nsys" "$OUT\raw\nsys.nsys-rep"
```

These warnings are harmless and expected without admin rights: *CPU context switches trace / CPU sampling requires
administrative privileges, disabling*. In the GUI's diagnostics you'll also see *CUDA hardware tracing is not
supported on this system. A legacy (software instrumented) trace was collected instead*, which is also harmless.

`nsys stats` also leaves `raw\nsys.sqlite` (git-ignored, can be hundreds of MB). Delete it once the CSVs
exist; the GUI only needs the `.nsys-rep`.

### The exported numbers (`$OUT\nsys_*.csv`)

| File | Contains | Use it for |
|---|---|---|
| `nsys_cuda_gpu_kern_sum.csv` | every kernel: Time (%), Total Time, Instances | **top kernels** = first rows; **kernels per step** = sum of Instances ÷ 20; **GPU busy** ≈ sum of Total Time ÷ the `:profiled` time in `nsys_nvtx_sum.csv` |
| `nsys_cuda_api_sum.csv` | CPU-side CUDA calls | **syncs per step** = `cudaStreamSynchronize` Num Calls ÷ 20; `cudaLaunchKernel` = launches. Ignore the `cudaProfilerStart` row |
| `nsys_nvtx_sum.csv` | `:profiled`, `:step`, `:load`, `:h2d`, `:fwd`, `:bwd`, `:opt` (+ `cuBLAS:` call ranges) | CPU-side times; **load share** = `:load` ÷ `:step` |
| `nsys_cuda_gpu_mem_*_sum.csv` | copies | small for BERT (token ids and masks), for completeness |

### Reading the GUI

Open Nsight Systems → *File → Open* → `$OUT\raw\nsys.nsys-rep`. Expand rows with the triangles. The rows that matter:

- **CUDA HW (NVIDIA RTX 3000 Ada …)** shows what the GPU did: kernels, and the memcpy/memset rows per stream. **Gaps = GPU
  idle.** Its **NVTX** sub-row is the GPU projection of the ranges, i.e. how long `fwd` / `bwd` / `opt` took *on the GPU*.
- **GPU Metrics** (from `--gpu-metrics-devices`) has *SMs Active*, *SM Issue*, *Tensor Active*, *DRAM Read/Write Bandwidth*
  and *PCIe RX/TX Throughput*.
- **Processes → python.exe → Threads.** The main thread carries the **NVTX** row (`profiled › step › load / h2d / fwd /
  bwd / opt`, CPU time) and the **CUDA API** row (launches, syncs). The backward kernels are launched by a second
  thread (PyTorch's autograd engine). DataLoader workers (stage 2a onwards) are separate `python.exe` processes with no CUDA rows.
- The CPU-side `fwd` / `bwd` ranges look tiny because kernel launches are asynchronous. For GPU time per phase, read
  the NVTX row **under CUDA HW**.

**Two-step zoom:** drag across two consecutive `step` ranges in the main-thread NVTX row → right-click → *Zoom into
Selection*.
**One layer:** BERT-base has 12 identical encoder layers. Zoom into one layer's run of kernels inside `fwd` to see a
single attention block, which is where stages 4a and 4b act.
**Stats in the GUI:** in the bottom pane, switch *Events View* to *Stats System View* → *CUDA GPU Kernel Summary*,
*CUDA API Summary*, *NVTX Range Summary* (the same numbers as the CSVs).

**Screenshot checklist (every capture):**
1. `timeline_2steps.png`: the two-step zoom with CUDA HW, GPU Metrics and the main thread's NVTX + CUDA API rows visible.
2. `kernels_top10.png`: *CUDA GPU Kernel Summary*, top 10.
3. The stage-specific view from [§6](#6-what-to-capture-for-each-stage).

## 5. Nsight Compute — one kernel in depth

About 1 minute per kernel. Profile the **top 3** kernels of a stage, one report each.

### Pick the kernels

Take the first three rows of this stage's `nsys_cuda_gpu_kern_sum.csv`. The regex is matched against the **full name
that nsys shows**, so use a distinctive piece of it made of letters, digits and `_`. If two of the top kernels share a
prefix, keep enough of the name to tell them apart. For Triton kernels (compile stages), drop the trailing number.

| Name in nsys (real names from the baseline) | Regex |
|---|---|
| `ampere_sgemm_64x64_nn` | `ampere_sgemm_64x64_nn` |
| `ampere_sgemm_128x64_tn` | `ampere_sgemm_128x64_tn` |
| `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x128_…>(…)` | `cutlass_80_simt_sgemm` |
| TF32 / BF16 stages: names containing `tf32` / `bf16` (e.g. `…bf16_s1688gemm…`) | that stem |
| compile stages: `triton_…_fused_…_<n>` | the name without `_<n>` |

### Capture (repeat with `$I = 2, 3` for the next kernels)

```powershell
$TOOL = "ncu"
$OUT  = "results\profiles\$STAGE\bert\$TOOL\$(Get-Date -Format yyyyMMdd-HHmm)"
New-Item -ItemType Directory -Force "$OUT\raw" | Out-Null
$K = "ampere_sgemm_64x64_nn"; $I = 1
& $NCU --profile-from-start off --kernel-name-base demangled -k "regex:$K" --launch-count 1 --set full `
    --target-processes all --force-overwrite -o "$OUT\raw\ncu_$I" `
    $PY tools/venv_exec.py -m tools.profile_run --config $CFG --steps 3 --warmup-s 20
& $NCU --import "$OUT\raw\ncu_$I.ncu-repz" --page details --csv | Out-File -Encoding utf8 "$OUT\ncu_details_$I.csv"
```

- `--profile-from-start off` makes ncu profile only between `cudaProfilerStart` and `cudaProfilerStop`, i.e. the 3
  steady-state steps, **on every thread**. Do *not* use `--nvtx-include "profiled/"`: NVTX ranges are per thread, and the
  backward kernels are launched by the autograd thread, so a range filter silently skips them.
- Compile stages (4b onwards): use `--warmup-s 60`.
- Harmless warning: *Backing up device memory in system memory. Kernel replay might be slow.*
- *No kernels were profiled* means the regex matched nothing. ncu then lists every kernel name it saw; pick from that list.

### Reading the GUI

Open Nsight Compute → *File → Open* → `$OUT\raw\ncu_1.ncu-repz`. On the **Details** page:

| Section | Read | Tells you |
|---|---|---|
| GPU Speed Of Light Throughput | *Compute (SM) Throughput* %, *Memory Throughput* % | whichever is near its limit decides it: compute-bound or memory-bound |
| Roofline charts: *Overview*, *Hierarchical … (Single Precision)*, *Hierarchical … (Tensor Core)* | hover the point: arithmetic intensity (FLOP/byte) and performance (FLOP/s) | where the GEMM sits. FP32 GEMMs are on the Single Precision chart, TF32/BF16 on the Tensor Core chart |
| Compute Workload Analysis | *Pipe Utilization* chart | tensor pipe vs FMA (FP32 CUDA-core) pipe |
| Memory Workload Analysis | DRAM throughput, L1/L2 hit rates | why element-wise kernels (LayerNorm, GELU, softmax) are slow |
| Occupancy | achieved vs theoretical | latency hiding |

Exact pipe numbers: on the **Raw** page, search `pipe_tensor_cycles_active_v2` (tensor pipe %) and `pipe_fma_cycles_active`
(FP32 pipe %). The baseline's `ampere_sgemm_*` GEMMs run on the FMA pipe with tensor pipe 0 %: real FP32.

**Before vs after:** open the baseline report, click **Add Baseline**, then open the final report for the
corresponding GEMM. Every metric then shows the change, and both points appear on the roofline.

**Caveats:**
- ncu locks the clocks at base frequency and replays each kernel many times, so its durations are not training durations.
  Use percentages, ratios and roofline placement.
- ncu's roofline uses the GPU's spec peaks. At its 50 W limit this laptop actually reaches FP32 8.95, TF32 22.3 and
  BF16 43.5 TFLOPS and 227 GB/s DRAM (`results/machine/ceilings.json`, `results/figures/machine_roofline.png`).
  Quote kernel performance as a % of those.

## 6. What to capture for each stage

Each stage changes one thing (the header comment of its config file says what). Profile the stages in order and compare
each capture with the previous stage's. BERT has no stage 1: loading text is cheap, so the workers come with stage 2a.
Stages 3–4 use fixed pad-128 shapes; stages 5a and 5b are alternatives, both on top of 4c.

| Stage | Capture | Look at | Should show | Record in notes.md |
|---|---|---|---|---|
| `baseline` | nsys, ncu ×3 | two-step zoom; CUDA API row; kernel summary | the GPU is busy almost all the time (`load` ≈ 1 % of the step); a `cudaStreamSynchronize` every step from `loss.item()`; FP32 SIMT GEMMs (`ampere_sgemm_*`, `cutlass_80_simt_sgemm_*`), tensor pipe 0 % | load share, GPU busy %, kernels/step, syncs/step, top-3 kernels + Time % |
| `stage2a_pretokenized` | nsys (optional) | main-thread `load` | `load` shrinks further (cached tokens + 2 workers); little else changes, and the suite numbers carry this stage | load share |
| `stage3a_nosync` | nsys | CUDA API row; zoom out to all 20 steps | the per-step `cudaStreamSynchronize` is gone; the CPU launches ahead of the GPU | syncs/step, GPU busy % |
| `stage3b_tf32` | ncu ×3 (kernel names from its nsys run or the 3a one) | Compute Workload Analysis; Raw `pipe_tensor_cycles_active_v2` | the GEMMs switch to TF32 tensor-core kernels; tensor pipe > 0 | tensor %, FMA %, AI + FLOP/s of the top GEMM |
| `stage3c_bf16` | nsys, ncu ×3 | kernel summary; GPU Metrics *Tensor Active* | BF16 GEMMs get much shorter; softmax, LayerNorm and GELU stay element-wise kernels, and autocast adds cast kernels. That part doesn't speed up | time share: GEMMs vs element-wise + cast; tensor pipe % |
| `stage4a_sdpa` | nsys | kernel summary; one-layer zoom inside `fwd` and `bwd` | eager attention = batched matmul, softmax, dropout, batched matmul (several kernels per layer, forward and backward) → one fused attention kernel per layer forward, one or two backward | attention kernels per step and their time, 3c vs 4a |
| `stage4b_compile` | nsys | kernel summary; one-layer zoom | `triton_` kernels fuse GELU, LayerNorm, dropout and residual adds; kernels/step drops; fewer launch gaps | kernels/step (3c → 4a → 4b) |
| `stage4c_fused_opt` | nsys | GPU-projected `opt` range | AdamW's many launches collapse into a few fused kernels | `opt` GPU time, kernels inside `opt` |
| `stage5a_dynamic_pad` | nsys (+ [§7](#7-counting-recompiles-stage-5a)) | zoom out to all 20 steps | step length varies with the longest sentence in each batch (up to 16 shapes); a recompile shows up as a long CPU-only stretch with an idle GPU | shortest / longest step; recompiles |
| `final` (= `stage5b_buckets`) | nsys, ncu ×3 | zoom out to all 20 steps | only 4 step lengths (buckets 16 / 32 / 64 / 128), no recompiles. This is also the **"after" set**: the same screenshots as the baseline | step lengths seen; ncu *Add Baseline* against the baseline |

`final.toml` has exactly the settings of `stage5b_buckets.toml`: profile it once, as `$STAGE = "final"`.

## 7. Counting recompiles (stage 5a)

`torch.compile` recompiles when it meets a new sequence length until it switches to dynamic-shape kernels. To count
the recompiles, run the profiling target **without** a profiler, with PyTorch's recompile log on:

```powershell
$env:TORCH_LOGS = "recompiles"
& $PY tools/venv_exec.py -m tools.profile_run --config configs/bert/stage5a_dynamic_pad.toml --steps 20 --warmup-s 45 2>&1 |
    Select-String "Recompiling" | Tee-Object -FilePath "$OUT\recompiles.txt"
Remove-Item Env:TORCH_LOGS
```

Write the count (and whether any land after the warmup) into `notes.md`. Do the same for `final` (buckets): the
expectation is that it stops recompiling within the warmup.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `hpc.env.PreflightError: Pre-flight failed: …` before anything runs | `tools/profile_run.py` checks the same gate as the suites: plug in AC, set Power mode = Best performance, then `uv run python -m hpc.env --preflight`. |
| `ImportError: … pyarrow … An Application Control policy has blocked this file`, or `InductorError: ImportError: DLL load failed while importing cuda_utils` | Smart App Control blocks unsigned DLLs: pyarrow's (`arrow_acero.dll`, `parquet.dll`, so every BERT run fails) and the launcher Triton builds at run time (`cuda_utils….pyd` under `%USERPROFILE%\.cache\hpc-train-opt\triton\`, so every `torch.compile` stage fails, ResNet-50 too). Suites are affected as well. Check with `uv run python -c "import pyarrow.dataset"`, and in Event Viewer → Applications and Services Logs → Microsoft → Windows → CodeIntegrity → Operational (event 3077). **Only turning Smart App Control off fixes both** (Windows Security → App & browser control → Smart App Control settings). Read the dialog first: on many Windows 11 builds it can't be turned back on without resetting Windows. Rewriting `hpc/data/text.py` to avoid pyarrow would fix BERT only: Triton must build a fresh DLL, so no code change gets the compile stages (4b, 4c, final) past the block. This is your call. |
| nsys *No reports were generated*, ncu exits at once, or `No module named 'torch'` | Either the app itself fails (check the line above first), or you launched through `uv run` / `.venv\Scripts\python.exe`. Run `$PY tools/venv_exec.py -m tools.profile_run …` once **without** the profiler: if it fails there too, the problem is not the profiler. |
| ncu prints `ERR_NVGPUCTRPERM` | GPU performance counters not enabled for all users: [§1](#1-once-per-machine). |
| ncu: *No kernels were profiled* | The regex matched nothing. Pick a name from the list ncu printed. |
| Compile stages: long CPU-only stretches or a huge first step in the capture | Cold Inductor cache. Run the stage's suite first, or raise `--warmup-s` (nsys 120, ncu 60). For 5a, CPU-only stretches are also how recompiles look: [§7](#7-counting-recompiles-stage-5a). |
| GUI very slow, report hundreds of MB | `--capture-range=cudaProfilerApi` was dropped, so the whole warmup was recorded. |
| `torch.compile` errors after a driver or PyTorch update | Delete `%USERPROFILE%\.cache\hpc-train-opt\` (Inductor + Triton caches) and rerun. |
| The profiled run is slower than the suite | Expected (profiler overhead). Never quote it. |

**Time budget:**

| Task | Time |
|---|---|
| nsys | ~2 min per stage, ≈ 25 min for all 10 (compile stages take longer) |
| ncu ×3 for baseline, 3b, 3c and final | ≈ 15 min |
| recompile count | ≈ 5 min |
| **Total** | **≈ 45 min – 1 h** |

---

## Appendix: what replaced the old Python tools

Profiling used to be scripted. Everything Nsight shows directly was removed from the code. The launch target
(`tools/profile_run.py`, `tools/venv_exec.py`) stays. The timing side stays too: suites, per-phase timers, telemetry, microbenchmarks,
tables and figures, because Nsight doesn't produce those.

| Removed | What it did | Get it now |
|---|---|---|
| `tools/profile.py --tool nsys` | nsys capture of 20 steady-state steps + `nsys stats` CSVs in a time-stamped folder | [§4](#4-nsight-systems--the-timeline): the same two commands; read the report in the Nsight Systems GUI |
| `tools/profile.py --tool ncu` | picked the top-3 kernels from the latest nsys summary, built name regexes, one ncu pass each, exported CSVs | [§5](#5-nsight-compute--one-kernel-in-depth): top 3 from the kernel summary → regex table → ncu command → Nsight Compute GUI. The old version filtered on the NVTX range `profiled/`, which silently skipped every backward kernel (autograd thread); `--profile-from-start off` fixes that |
| `tools/profile.py --tool torch`, `profile_run.py --torch-profiler`, HTA | Perfetto trace, top kernel/op tables, GPU idle %, share of idle that is host-wait | Nsight Systems: gaps in CUDA HW = GPU idle; the main-thread `load` range above them = host wait; *CUDA GPU Kernel Summary* = top kernels; *CUDA API Summary* = CPU-side launch/sync cost; GPU busy ≈ kernel time ÷ `:profiled` time. The committed baseline torch/HTA results in `results/profiles/baseline/` stay as data |
| `tools/profile.py --tool bench` | N timed runs of one config → `results/raw/variants.csv` | not a profiler: the suites contain every stage; for an ad-hoc run, `uv run python -m hpc.train --config <cfg> --mode bench --suite <name> --repeat <r>` |
| `tools/profile.py --tool pyspy` | py-spy flamegraph of training + DataLoader workers | not needed for BERT (loader ≈ 1 % of a step); ResNet keeps it: [GUIDE_resnet50.md §8](GUIDE_resnet50.md#8-py-spy--where-the-loaders-cpu-time-goes) |
| `analysis/compare.py` | baseline vs final: bench medians + "profile facts" (HTA idle %, top-3 nsys kernels, kernels launched) | bench half: `uv run python -m analysis.tables --suite final --baseline resnet50/baseline bert/baseline` (each model against its own baseline); profile facts: *CUDA GPU Kernel Summary* (Time %, sum of Instances) |
| `analysis/ncu.py` | from the ncu raw export: tensor + SIMT FLOPs, DRAM bytes, arithmetic intensity, achieved TFLOPS, tensor pipe %, SM/DRAM speed-of-light % | Nsight Compute Details page: Speed Of Light, Roofline charts (hover a point), Compute Workload Analysis; Raw page for exact metrics |
| `analysis/plots.py` `fig_kernel_roofline` | baseline and final kernels on the measured roofline | Nsight Compute roofline with *Add Baseline* (screenshot); measured ceilings in `results/figures/machine_roofline.png` |
| `tools/cold_cache_run.ps1` | cold-cache bench runs (RAMMap) | ResNet only: [GUIDE_resnet50.md §7](GUIDE_resnet50.md#7-rammap--what-sits-in-ram-and-cold-cache-runs) |
