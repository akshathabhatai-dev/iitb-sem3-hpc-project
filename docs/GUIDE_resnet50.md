# Profiling guide — ResNet-50

How to profile every ResNet-50 stage by hand with **Nsight Systems** (timeline), **Nsight Compute**
(one kernel in depth), **RAMMap** (file cache) and **py-spy** (Python CPU time). BERT has its own guide:
[GUIDE_bert.md](GUIDE_bert.md).

The two halves of the evaluation:
- **Timing** = the suites (`uv run python -m hpc.bench --suite …`, see [RUNBOOK.md](RUNBOOK.md)). They run
  every stage several times under the thermal protocol and give throughput, step time and speedups.
- **Evidence** = this guide. It shows *why* a stage is faster: timelines, kernel names, counts and shares.

> **Never quote speed from a profiled run.** Nsight Systems slows the run down, and Nsight Compute locks the
> clocks and replays kernels. Take img/s, step time and speedups from the suite CSVs. Take shares, counts,
> kernel names and screenshots from here.

Contents: [1 Once per machine](#1-once-per-machine) · [2 Every session](#2-every-session) ·
[3 A folder per capture](#3-a-folder-per-capture) · [4 Nsight Systems](#4-nsight-systems--the-timeline) ·
[5 Nsight Compute](#5-nsight-compute--one-kernel-in-depth) · [6 What to capture per stage](#6-what-to-capture-for-each-stage) ·
[7 RAMMap](#7-rammap--what-sits-in-ram-and-cold-cache-runs) · [8 py-spy](#8-py-spy--where-the-loaders-cpu-time-goes) ·
[9 Troubleshooting](#9-troubleshooting) · [Appendix](#appendix-what-replaced-the-old-python-tools)

---

## 1. Once per machine

| What | How |
|---|---|
| Nsight Systems + Nsight Compute | Installed on this laptop: Nsight Systems 2026.5.1, Nsight Compute 2026.3.1 (`C:\Program Files\NVIDIA Corporation\`). |
| GPU performance counters (needed by Nsight Compute) | NVIDIA Control Panel, **run as administrator** → Desktop → *Enable Developer Settings*; Developer → *Manage GPU Performance Counters* → *Allow access to the GPU performance counters to all users*. |
| RAMMap | Sysinternals RAMMap 1.63 is unpacked at `D:\Software\RAMMap\` on this laptop. Use **`RAMMap.exe`**: it is a 32-bit launcher that starts the 64-bit build itself. `RAMMap64a.exe` is the ARM build and won't run here. Run it once as administrator and accept the EULA. |

## 2. Every session

Laptop on **AC**, Windows *Power mode = Best performance*, **nothing else running**. The input pipeline is
CPU-bound, and CPU load also takes GPU power away through Dynamic Boost, which changes the timeline.
Open PowerShell at the repo root and paste this once per window:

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
itself. The program the profilers launch is always `tools/profile_run.py`. It warms up (cuDNN autotune,
compile, clocks), then runs a fixed number of steps between `cudaProfilerStart` and `cudaProfilerStop`.
It **refuses to start when the pre-flight gate fails** (battery, wrong power mode): on battery the
timeline itself changes (in a test, the loader's share of a ResNet step went from 27 % to 47 %).
`--force` skips the gate for trying commands out only; such captures are not evidence.
Each step is an NVTX range `step` containing `load / h2d / fwd / bwd / opt`.

**Order for each stage:**
1. The stage's suite has already run. Timing comes first, and for the compile stages (4b, 4c, final) the suite also
   leaves the compiled kernels in the Inductor cache, so warmup doesn't spend minutes compiling.
2. Nsight Systems.
3. Nsight Compute or RAMMap if [§6](#6-what-to-capture-for-each-stage) asks for it.

Run one profiler at a time.

## 3. A folder per capture

```powershell
$STAGE = "baseline"     # baseline, stage1a_workers, ... stage4b_compile, final  (final = stage4c_fused_opt)
$TOOL  = "nsys"         # nsys | ncu | rammap | pyspy
$CFG   = "configs/resnet50/$STAGE.toml"
$OUT   = "results\profiles\$STAGE\resnet50\$TOOL\$(Get-Date -Format yyyyMMdd-HHmm)"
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
# <stage> · resnet50 · <tool> · <date>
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

`nsys stats` also leaves `raw\nsys.sqlite` (~300 MB for 20 steps, git-ignored). Delete it once the CSVs
exist; the GUI only needs the `.nsys-rep`.

### The exported numbers (`$OUT\nsys_*.csv`)

| File | Contains | Use it for |
|---|---|---|
| `nsys_cuda_gpu_kern_sum.csv` | every kernel: Time (%), Total Time, Instances | **top kernels** = first rows; **kernels per step** = sum of Instances ÷ 20; **GPU busy** ≈ sum of Total Time ÷ the `:profiled` time in `nsys_nvtx_sum.csv` |
| `nsys_cuda_gpu_mem_size_sum.csv` | MB per copy kind | **H2D MB per step** = `[CUDA memcpy Host-to-Device]` Total (MB) ÷ 20 |
| `nsys_cuda_gpu_mem_time_sum.csv` | time per copy kind | H2D time per step |
| `nsys_cuda_api_sum.csv` | CPU-side CUDA calls | **syncs per step** = `cudaStreamSynchronize` Num Calls ÷ 20; `cudaLaunchKernel` = launches. Ignore the `cudaProfilerStart` row |
| `nsys_nvtx_sum.csv` | `:profiled`, `:step`, `:load`, `:h2d`, `:fwd`, `:bwd`, `:opt` (+ `cuDNN:` / `cuBLAS:` call ranges) | CPU-side times; **load share** = `:load` ÷ `:step` |

What to expect for the baseline. These numbers come from a 5-step test capture during development, so they're a sanity
check, not data: ~676 kernels per step, 3 `cudaStreamSynchronize` per step, H2D 38.5 MB per step
(= 64 × 3 × 224 × 224 float32), GPU busy ≈ 67 % (the suite's `gpu_span_frac` is 72 %).

### Reading the GUI

Open Nsight Systems → *File → Open* → `$OUT\raw\nsys.nsys-rep`. Expand rows with the triangles. The rows that matter:

- **CUDA HW (NVIDIA RTX 3000 Ada …)** shows what the GPU did: kernels, and the memcpy/memset rows per stream. **Gaps = GPU
  idle.** Its **NVTX** sub-row is the GPU projection of the ranges, i.e. how long `fwd` / `bwd` / `opt` took *on the GPU*.
- **GPU Metrics** (from `--gpu-metrics-devices`) has *SMs Active*, *SM Issue*, *Tensor Active*, *DRAM Read/Write Bandwidth*,
  *PCIe RX/TX Throughput* and *Async Copy Engine Active*.
- **Processes → python.exe → Threads.** The main thread carries the **NVTX** row (`profiled › step › load / h2d / fwd /
  bwd / opt`, CPU time) and the **CUDA API** row (launches, syncs). The backward kernels are launched by a second
  thread (PyTorch's autograd engine). DataLoader workers are separate `python.exe` processes with no CUDA rows.
- The CPU-side `fwd` / `bwd` ranges look tiny because kernel launches are asynchronous: the CPU queues the work and
  moves on. For GPU time per phase, read the NVTX row **under CUDA HW**.

**Two-step zoom:** drag across two consecutive `step` ranges in the main-thread NVTX row → right-click → *Zoom into
Selection*.
**Stats in the GUI:** in the bottom pane, switch *Events View* to *Stats System View* → *CUDA GPU Kernel Summary*,
*CUDA GPU MemOps Summary*, *CUDA API Summary*, *NVTX Range Summary* (the same numbers as the CSVs).

**Screenshot checklist (every capture):**
1. `timeline_2steps.png`: the two-step zoom with CUDA HW, GPU Metrics and the main thread's NVTX + CUDA API rows visible.
2. `kernels_top10.png`: *CUDA GPU Kernel Summary*, top 10.
3. The stage-specific view from [§6](#6-what-to-capture-for-each-stage).

## 5. Nsight Compute — one kernel in depth

About 1 minute per kernel. Profile the **top 3** kernels of a stage, one report each.

### Pick the kernels

Take the first three rows of this stage's `nsys_cuda_gpu_kern_sum.csv`. The regex is matched against the **full name
that nsys shows**, so use a distinctive piece of it made of letters, digits and `_`. Leave out tile sizes and layout
suffixes (`128x64`, `_nn`): cuDNN autotuning (stage 3a onwards) can pick a different tile between runs. For Triton
kernels (compile stages), drop the trailing number.

| Name in nsys (real names from the baseline) | Regex |
|---|---|
| `void wgrad_alg0_engine<float, (int)128, …>(…)` | `wgrad_alg0_engine` |
| `void cudnn::detail::dgrad_engine<float, (int)512, …>(…)` | `dgrad_engine` |
| `_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1` | `ampere_scudnn` |
| BF16 stages: `ampere_bf16_s1688gemm_…` | `ampere_bf16_s1688gemm` |
| compile stages: `triton_…_fused_…_<n>` | the name without `_<n>` |

### Capture (repeat with `$I = 2, 3` for the next kernels)

```powershell
$TOOL = "ncu"
$OUT  = "results\profiles\$STAGE\resnet50\$TOOL\$(Get-Date -Format yyyyMMdd-HHmm)"
New-Item -ItemType Directory -Force "$OUT\raw" | Out-Null
$K = "wgrad_alg0_engine"; $I = 1
& $NCU --profile-from-start off --kernel-name-base demangled -k "regex:$K" --launch-count 1 --set full `
    --target-processes all --force-overwrite -o "$OUT\raw\ncu_$I" `
    $PY tools/venv_exec.py -m tools.profile_run --config $CFG --steps 3 --warmup-s 20
& $NCU --import "$OUT\raw\ncu_$I.ncu-repz" --page details --csv | Out-File -Encoding utf8 "$OUT\ncu_details_$I.csv"
```

- `--profile-from-start off` makes ncu profile only between `cudaProfilerStart` and `cudaProfilerStop`, i.e. the 3
  steady-state steps, **on every thread**. Do *not* use `--nvtx-include "profiled/"`: NVTX ranges are per thread, and the
  backward kernels are launched by the autograd thread, so a range filter silently skips them. Two of the three top
  baseline kernels are backward kernels.
- Compile stages (4b, final): use `--warmup-s 60`.
- Harmless warning: *Backing up device memory in system memory. Kernel replay might be slow.*
- *No kernels were profiled* means the regex matched nothing. ncu then lists every kernel name it saw; pick from that list.

### Reading the GUI

Open Nsight Compute → *File → Open* → `$OUT\raw\ncu_1.ncu-repz`. On the **Details** page:

| Section | Read | Tells you |
|---|---|---|
| GPU Speed Of Light Throughput | *Compute (SM) Throughput* %, *Memory Throughput* % | whichever is near its limit decides it: compute-bound or memory-bound |
| Roofline charts: *Overview*, *Hierarchical … (Single Precision)*, *Hierarchical … (Tensor Core)* | hover the point: arithmetic intensity (FLOP/byte) and performance (FLOP/s) | where the kernel sits. FP32 kernels are on the Single Precision chart, TF32/BF16 on the Tensor Core chart |
| Compute Workload Analysis | *Pipe Utilization* chart | tensor pipe vs FMA (FP32 CUDA-core) pipe |
| Memory Workload Analysis | DRAM throughput, L1/L2 hit rates | why a memory-bound kernel is slow |
| Occupancy | achieved vs theoretical | latency hiding |

Exact pipe numbers: on the **Raw** page, search `pipe_tensor_cycles_active_v2` (tensor pipe %) and `pipe_fma_cycles_active`
(FP32 pipe %). A development capture of the baseline `wgrad_alg0_engine` read tensor 0 %, FMA ~42 %, SM 52 %,
Memory 65 %: real FP32, no tensor cores.

**Before vs after:** open the baseline report, click **Add Baseline**, then open the final report for the same kernel
family. Every metric then shows the change, and both points appear on the roofline.

**Caveats:**
- ncu locks the clocks at base frequency and replays each kernel many times, so its durations are not training durations.
  Use percentages, ratios and roofline placement.
- ncu's roofline uses the GPU's spec peaks. At its 50 W limit this laptop actually reaches FP32 8.95, TF32 22.3 and
  BF16 43.5 TFLOPS and 227 GB/s DRAM (`results/machine/ceilings.json`, `results/figures/machine_roofline.png`).
  Quote kernel performance as a % of those.

## 6. What to capture for each stage

Each stage changes one thing (the header comment of its config file says what). Profile the stages in order and compare
each capture with the previous stage's.

| Stage | Capture | Look at | Should show | Record in notes.md |
|---|---|---|---|---|
| `baseline` | nsys, ncu ×3, RAMMap [§7a](#7-rammap--what-sits-in-ram-and-cold-cache-runs), py-spy [§8](#8-py-spy--where-the-loaders-cpu-time-goes) | two-step zoom: main-thread `load` against the CUDA HW row; CUDA API row; memcpy row | the GPU is idle while `load` decodes JPEGs on the main thread (suite: 27 % of the step); 3 `cudaStreamSynchronize` per step (`loss.item()` + pageable copies); pageable H2D 38.5 MB/step; FP32 kernels, tensor pipe 0 % | load share, GPU busy %, kernels/step, syncs/step, H2D MB/step, top-3 kernels + Time % |
| `stage1a_workers` | nsys | two-step zoom | `load` shrinks to a short wait for a batch the workers already decoded; the GPU gaps shrink | load share, GPU busy % |
| `stage1b_prefetch` | nsys | CUDA HW memcpy row against the kernel row; GPU Metrics *Async Copy Engine Active* against *SMs Active* | the H2D copy of the next batch runs on a second stream **while** the current step's kernels run (overlap); pinned source memory; syncs/step should drop to the one from `loss.item()` | overlap screenshot; syncs/step |
| `stage2a_uint8_gpu` | nsys | `nsys_cuda_gpu_mem_size_sum.csv`; kernel summary | H2D MB/step ÷ 4 (38.5 → 9.6); a small cast + normalise kernel appears on the GPU | H2D MB/step |
| `stage2b_shards` | RAMMap cold runs [§7b](#7-rammap--what-sits-in-ram-and-cold-cache-runs) (nsys optional) | — | per-file JPEGs vs pre-resized shards read from a cold NVMe. This is a timing result, not a profile | cold vs warm img/s (from `analysis.tables`) |
| `stage3a_nosync` | nsys | CUDA API row; zoom out to all 20 steps | the per-step `cudaStreamSynchronize` is gone; the CPU launches the next step while the GPU is still busy; no gaps in CUDA HW | syncs/step, GPU busy % |
| `stage3b_tf32` | ncu ×3 (kernel names from its nsys run or the 3a one) | Compute Workload Analysis; Raw `pipe_tensor_cycles_active_v2` | convolution/GEMM kernels switch to tensor-core variants; tensor pipe > 0 | tensor %, FMA %, AI + FLOP/s of the top kernel |
| `stage3c_bf16` | nsys, ncu ×3 | kernel summary; GPU Metrics *Tensor Active* | BF16 kernels; new autocast cast kernels. The time share of convolutions vs element-wise + cast kernels is the input for "why ~1.8× and not 2×" | time share: top conv kernels vs element-wise + cast; tensor pipe % |
| `stage4a_channels_last` | nsys | kernel summary, search `nchwToNhwc` / `nhwcToNchw` | the NCHW↔NHWC transpose kernels around the tensor-core convolutions disappear | transpose-kernel time, 3c vs 4a |
| `stage4b_compile` | nsys | kernel summary; two-step zoom | `triton_` fused kernels replace many small element-wise kernels; kernels/step drops; fewer launch gaps | kernels/step (3c → 4a → 4b) |
| `final` (= `stage4c_fused_opt`) | nsys, ncu ×3 | GPU-projected `opt` range | the optimizer's many launches collapse into a few fused kernels. This is also the **"after" set**: the same screenshots as the baseline | `opt` GPU time, kernels/step; ncu *Add Baseline* against the baseline |

`final.toml` has exactly the settings of `stage4c_fused_opt.toml`: profile it once, as `$STAGE = "final"`.

## 7. RAMMap — what sits in RAM, and cold-cache runs

Food-101 (5 GB) fits in the Windows file cache (64 GB RAM). After one pass, every "disk" read is really a RAM read.
RAMMap shows this, and it empties the cache for cold runs.

**(a) Show that "warm" means RAM (one screenshot).** Do this right after a warm baseline run, e.g. the suite.
1. Start `RAMMap.exe` **as administrator** → *File Summary* tab → sort by **Standby**. The Food-101 JPEGs
   (`…\data\food-101\…`) are at the top, with their MB in Standby. Screenshot → `results\profiles\baseline\resnet50\rammap\<stamp>\standby.png`.
2. Then *Empty → Empty Standby List*, and *File → Refresh* (F5): they're gone.

**(b) Cold-cache timing** (stall ladder S3 / storage tier "cold NVMe"). This is a **benchmark**, so the pre-flight rules apply.
Open an **elevated** PowerShell at the repo root. Before each repeat, empty the standby list, either by clicking *Empty → Empty Standby List*
in RAMMap or with the identical command-line flag `-Et` used here:

```powershell
$RAMMAP = "D:\Software\RAMMap\RAMMap.exe"
foreach ($r in 0..2) {
    Start-Process $RAMMAP -ArgumentList "-AcceptEula", "-Et" -Wait      # = Empty -> Empty Standby List
    Start-Sleep -Seconds 5
    .venv\Scripts\python.exe -m hpc.train --config configs/resnet50/baseline.toml --mode bench `
        --suite step1_cold --repeat $r --set run.cache_state=cold
}
```

Optionally, do the same for the shards (`configs/resnet50/stage2b_shards.toml`, `--suite step2_cold`). Then compare with the warm
rows: `uv run python -m analysis.tables --suite step1_cold` (and `step2_cold`) against `--suite step2_data`.
(`.venv\Scripts\python.exe` is fine here: nothing is profiling it, and `uv` may not be on the elevated PATH.)

## 8. py-spy — where the loader's CPU time goes

This is optional and baseline-only (plus `stage1a_workers` to see the work move into the workers). It answers *decode vs
crop/resize vs to-tensor vs normalise*. Nsight Systems can't answer that here: its Python sampling (`--python-sampling`) records
nothing on Windows without an elevated shell. py-spy attaches to a training that is **already running**:

```powershell
$TOOL = "pyspy"
$OUT  = "results\profiles\$STAGE\resnet50\$TOOL\$(Get-Date -Format yyyyMMdd-HHmm)"
New-Item -ItemType Directory -Force $OUT | Out-Null
$run = Start-Process $PY -ArgumentList "tools/venv_exec.py", "-m", "tools.profile_run", "--config", $CFG, `
    "--warmup-s", "120", "--steps", "1" -PassThru -NoNewWindow
Start-Sleep -Seconds 45                                                    # reach steady state first
.venv\Scripts\py-spy.exe record --pid $run.Id --subprocesses --rate 100 --duration 30 `
    --format flamegraph -o "$OUT\flamegraph.svg"
$run | Wait-Process
```

Open `flamegraph.svg` in a browser (click to zoom, Ctrl+F to search):
- **Baseline:** loading runs inside the main process: `next_batch` → `__getitem__` → PIL decode, RandomResizedCrop, ToTensor, Normalize.
- **Stage 1a:** the same work sits under the DataLoader worker processes (`_worker_loop`).

Record the share of samples in decode / crop+resize / to-tensor / normalise.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| Compile stages (4b, final): `InductorError: ImportError: DLL load failed while importing cuda_utils: An Application Control policy has blocked this file` | Smart App Control blocks the launcher DLL Triton builds at run time (`%USERPROFILE%\.cache\hpc-train-opt\triton\…\cuda_utils….pyd`). No code change gets past it; only turning Smart App Control off does (it also blocks BERT's pyarrow). Details and the warning about turning it back on: [GUIDE_bert.md §8](GUIDE_bert.md#8-troubleshooting). Status 2026-10-24: it is On, so stages 4b, 4c and final fail. |
| `hpc.env.PreflightError: Pre-flight failed: …` before anything runs | `tools/profile_run.py` checks the same gate as the suites: plug in AC, set Power mode = Best performance, then `uv run python -m hpc.env --preflight`. |
| nsys *No reports were generated*, ncu exits at once, or `No module named 'torch'` | You launched through `uv run` or `.venv\Scripts\python.exe`. Use `$PY tools/venv_exec.py -m tools.profile_run …` exactly. Run that line once **without** the profiler first: if it fails there too, the problem is not the profiler. |
| ncu prints `ERR_NVGPUCTRPERM` | GPU performance counters not enabled for all users: [§1](#1-once-per-machine). |
| ncu: *No kernels were profiled* | The regex matched nothing. Pick a name from the list ncu printed. From stage 3a on (autotuning), use a shorter stem. |
| Compile stages: long CPU-only stretches or a huge first step in the capture | Cold Inductor cache. Run the stage's suite first, or raise `--warmup-s` (nsys 120, ncu 60). |
| GUI very slow, report hundreds of MB | `--capture-range=cudaProfilerApi` was dropped, so the whole warmup was recorded. |
| `torch.compile` errors after a driver or PyTorch update | Delete `%USERPROFILE%\.cache\hpc-train-opt\` (Inductor + Triton caches) and rerun. |
| The profiled run is slower than the suite | Expected (profiler overhead). Never quote it. |

**Time budget:**

| Task | Time |
|---|---|
| nsys | ~2 min per stage, ≈ 25 min for all 11 (compile stages take longer) |
| ncu ×3 for baseline, 3b, 3c and final | ≈ 15 min |
| RAMMap cold runs | ≈ 15 min per config |
| py-spy | ≈ 5 min |
| **Total** | **≈ 1–1.5 h** |

---

## Appendix: what replaced the old Python tools

Profiling used to be scripted. Everything Nsight or RAMMap shows directly was removed from the code. The launch target
(`tools/profile_run.py`, `tools/venv_exec.py`) stays. The timing side stays too: suites, per-phase timers, telemetry, microbenchmarks,
tables and figures, because Nsight doesn't produce those.

| Removed | What it did | Get it now |
|---|---|---|
| `tools/profile.py --tool nsys` | nsys capture of 20 steady-state steps + `nsys stats` CSVs in a time-stamped folder | [§4](#4-nsight-systems--the-timeline): the same two commands; read the report in the Nsight Systems GUI |
| `tools/profile.py --tool ncu` | picked the top-3 kernels from the latest nsys summary, built name regexes, one ncu pass each, exported CSVs | [§5](#5-nsight-compute--one-kernel-in-depth): top 3 from the kernel summary → regex table → ncu command → Nsight Compute GUI. The old version filtered on the NVTX range `profiled/`, which silently skipped every backward kernel (autograd thread); `--profile-from-start off` fixes that |
| `tools/profile.py --tool torch`, `profile_run.py --torch-profiler`, HTA | Perfetto trace, top kernel/op tables, GPU idle %, share of idle that is host-wait | Nsight Systems: gaps in CUDA HW = GPU idle; the main-thread `load` range above them = host wait; *CUDA GPU Kernel Summary* = top kernels; *CUDA API Summary* = CPU-side launch/sync cost; GPU busy ≈ kernel time ÷ `:profiled` time. The committed baseline torch/HTA results in `results/profiles/baseline/` stay as data |
| `tools/profile.py --tool bench` | N timed runs of one config → `results/raw/variants.csv` | not a profiler: the suites contain every stage; for an ad-hoc run, `uv run python -m hpc.train --config <cfg> --mode bench --suite <name> --repeat <r>` |
| `tools/profile.py --tool pyspy` | py-spy flamegraph, launched under py-spy (start-up included) | [§8](#8-py-spy--where-the-loaders-cpu-time-goes): py-spy **attached** to a running training (steady state only) |
| `analysis/compare.py` | baseline vs final: bench medians + "profile facts" (HTA idle %, top-3 nsys kernels, kernels launched) | bench half: `uv run python -m analysis.tables --suite final --baseline resnet50/baseline bert/baseline` (each model against its own baseline); profile facts: *CUDA GPU Kernel Summary* (Time %, sum of Instances) |
| `analysis/ncu.py` | from the ncu raw export: tensor + SIMT FLOPs, DRAM bytes, arithmetic intensity, achieved TFLOPS, tensor pipe %, SM/DRAM speed-of-light % | Nsight Compute Details page: Speed Of Light, Roofline charts (hover a point), Compute Workload Analysis; Raw page for exact metrics |
| `analysis/plots.py` `fig_kernel_roofline` | baseline and final kernels on the measured roofline | Nsight Compute roofline with *Add Baseline* (screenshot); measured ceilings in `results/figures/machine_roofline.png` |
| `tools/cold_cache_run.ps1` | elevated: empty the standby list, then one cold bench repeat, ×3 | [§7b](#7-rammap--what-sits-in-ram-and-cold-cache-runs): RAMMap *Empty Standby List*, then the bench command, ×3 |
