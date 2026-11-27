# Profiling guide — ResNet-50

How to profile every ResNet-50 stage with **Nsight Systems** (timeline), **Nsight Compute** (one kernel in depth),
**RAMMap** (file cache) and **py-spy** (Python CPU time). One command per capture: `tools\capture.bat`. What the views and numbers *mean* in the course's terms (reading method,
formulas, traps, each stage's concept): [PROFILING_CONCEPTS.md](PROFILING_CONCEPTS.md). The baseline done once, as
questions and answers with the measured numbers: [QA_resnet50.md](QA_resnet50.md).

The two halves of the evaluation:
- **Timing** = the suites (`uv run python -m hpc.bench --suite …`, see [RUNBOOK.md](RUNBOOK.md)). They run
  every stage several times under the thermal protocol and give throughput, step time and speedups.
- **Evidence** = this guide. It shows *why* a stage is faster: timelines, kernel names, counts and shares.

> **Never quote speed from a profiled run.** Nsight Systems slows the run down, and Nsight Compute locks the
> clocks and replays kernels. Take img/s, step time and speedups from the suite CSVs. Take shares, counts,
> kernel names and screenshots from here.

Contents: [1 Once per machine](#1-once-per-machine) · [2 Every session, and the order per stage](#2-every-session-and-the-order-per-stage) ·
[3 The capture script](#3-the-capture-script) · [4 Nsight Systems](#4-nsight-systems--the-timeline) ·
[5 Nsight Compute](#5-nsight-compute--one-kernel-in-depth) · [6 What to capture per stage](#6-what-to-capture-for-each-stage) ·
[7 RAMMap](#7-rammap--what-sits-in-ram-and-cold-cache-runs) · [8 py-spy](#8-py-spy--where-the-loaders-cpu-time-goes) ·
[9 Troubleshooting](#9-troubleshooting) · [Appendix](#appendix-what-replaced-the-old-python-tools)

---

## 1. Once per machine

| What | How |
|---|---|
| Nsight Systems + Nsight Compute | Installed on this laptop: Nsight Systems 2026.5.1, Nsight Compute 2026.3.1 (`C:\Program Files\NVIDIA Corporation\`). The script finds them itself. |
| GPU performance counters (needed by Nsight Compute) | NVIDIA Control Panel, **run as administrator** → Desktop → *Enable Developer Settings*; Developer → *Manage GPU Performance Counters* → *Allow access to the GPU performance counters to all users*. |
| RAMMap | Sysinternals RAMMap 1.63 is unpacked at `D:\Software\RAMMap\` on this laptop. Use **`RAMMap.exe`**: it is a 32-bit launcher that starts the 64-bit build itself. `RAMMap64a.exe` is the ARM build and won't run here. Run it once as administrator and accept the EULA. |

## 2. Every session, and the order per stage

**Every session**
1. Laptop on **AC**, Windows *Power mode = Best performance*, **nothing else running**. The input pipeline is
   CPU-bound, and CPU load also takes GPU power away through Dynamic Boost, which changes the timeline.
2. Open a terminal at the repo root. cmd and PowerShell both work: the script is started through a `.bat`.
3. Check the gate:
   ```
   uv run python -m hpc.env --preflight
   ```
   You want `"preflight_failures": ""`. `pre_power_w: NaN` and `pre_reasons: 36` at idle are normal: the power sensor
   misreads at idle, and the power-cap/thermal flags are set even when idle.

**Per stage**, in the order of [§6](#6-what-to-capture-for-each-stage) (each stage right after the one it inherits). `<stage>` below is a placeholder: type the stage's
name instead (`baseline` or `stage1a_workers`), without the angle brackets.

| Step | Do | Details |
|---|---|---|
| 1 | **Time it**: `uv run python -m hpc.bench --suite stages --only resnet50/<stage>` (5 runs, ~10 min). It also fills the compile cache for stages 4b–final | [RUNBOOK §3](RUNBOOK.md#3-the-stages-suite-every-stage-one-at-a-time--10-min-per-stage-354-h-for-all-21) |
| 2 | **What did it buy?** `uv run python -m analysis.tables --stage resnet50/<stage>`: its `step x` over the stage before it, and whether that is beyond run-to-run noise. Compare with the stage's "suite should show" in §6. **How long did a step take?** `uv run python -m tools.query_results --suite stages --config resnet50/<stage> --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s` (below). **Figures for the analysis PDF**: `uv run python -m analysis.stage_figures resnet50/<stage>` (rerun after step 3 to get the per-library kernel panel; RUNBOOK §3 item 4) | §4 step 2 |
| 3 | `tools\capture.bat -Stage <stage> -Tool nsys` | [§4](#4-nsight-systems--the-timeline) step 1 |
| 4 | Read `notes.md` top-down: **Before -> after** (that speedup, then the profile next to the previous stage's: what changed and why), then the stage's numbers | §4 step 2 |
| 5 | Nsight Systems GUI: expand the rows, take 3 screenshots, write `saw:` in `notes.md` | §4 steps 3–6 |
| 6 | If §6 lists ncu: `tools\capture.bat -Stage <stage> -Tool ncu` (lists the kernels), then again with `-Kernels …` | [§5](#5-nsight-compute--one-kernel-in-depth) steps 1–2 |
| 7 | Nsight Compute GUI: read the sections, screenshots, `saw:`; **Add Baseline** with the previous stage's report | §5 steps 3–7 |
| 8 | Baseline only: RAMMap screenshot and py-spy | [§7a](#7-rammap--what-sits-in-ram-and-cold-cache-runs), [§8](#8-py-spy--where-the-loaders-cpu-time-goes) |
| 9 | Commit the capture folder (`raw\` is git-ignored automatically) and `results/raw/<machine>/stages.csv` | `git add results` |

You can also time all stages at once overnight (`uv run python -m hpc.bench --suite stages`) and then profile them one
by one: steps 2–9 per stage.

**Reading the timing of one stage** (step 2):
```
uv run python -m tools.query_results --suite stages --config resnet50/<stage> --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s
```
One row per run (5 runs), then a summary line.
- **Within one run (each row):** each run times ~100 consecutive steps in a 60 s window.
  - `step_ms_mean`: the average wall-clock time per step (data wait, copy, forward, backward, optimizer, sync).
  - `step_ms_p50`: the median step.
  - `step_ms_p95`: 1 step in 20 was slower than this.
  - `step_ms_cv`: how much steps vary within the run (std ÷ mean).
- **Across the 5 runs (the summary line):** the mean of the first column listed, with its min, max and cv. The std is
  cv × mean. Example, the baseline of 10 Nov: mean 810.9 ms, cv 0.030, so std ≈ 24 ms.
- **Speedups use the median samples/s** (`analysis.tables`), which one odd run can't drag.
- **A run that stands out** (much slower, a high `step_ms_p95`): add `cpu_pct_mean disk_read_mbps_mean power_limit_mean_w
  gpu_step_ms_mean` to `--cols`. Higher CPU % or disk reads with a normal GPU time means something else ran on the laptop:
  delete that row and re-run the same `--only` command (RUNBOOK §9). A lower power limit (35–37 W instead of ~40) is
  Dynamic Boost: normal, not a fault.


## 3. The capture script

`tools\capture.bat` starts `tools\capture.ps1`. The `.bat` is there because this machine blocks running `.ps1` files
directly; it also means the commands are the same in cmd and in PowerShell.

| Command | What it does |
|---|---|
| `tools\capture.bat -Stage baseline -Tool nsys` | Nsight Systems capture of 20 steady-state steps, exports, numbers, `notes.md` |
| `tools\capture.bat -Stage baseline -Tool ncu` | lists the top kernels of the stage's latest nsys capture (no profiling) |
| `tools\capture.bat -Stage baseline -Tool ncu -Kernels wgrad_alg0_engine,CUDAFunctor_add,dgrad_engine` | one Nsight Compute report per kernel, numbers, `notes.md` |
| `tools\capture.bat -Stage baseline -Tool pyspy` | py-spy flamegraph of a running training (§8) |
| `tools\capture.bat -Stage baseline -Tool cold -RamMap "D:\Software\RAMMap\RAMMap.exe"` | cold-cache **benchmark**, elevated window only (§7b) |
| `tools\capture.bat -Tool summary -Path <capture folder>` | prints the numbers of an existing nsys or ncu capture again |
| `tools\capture.bat -Stage stage1a_workers -Tool compare` | prints "Before -> after" for the stage's latest nsys capture: its speedup from the suite, and its profile next to the nearest earlier stage with an nsys capture (no profiling), and saves it as `compare.md` in that capture folder (`compare_vs_<stage>.md` with `-Against`) |
| `tools\capture.bat -Stage final -Tool compare -Against baseline` | the same against a stage of your choice: here, the whole ladder |
| add `-DryRun` | prints every command it would run, runs nothing |

Options: `-Steps N` (default 20 for nsys, 3 for ncu); `-WarmupS N` (default 45 for nsys, 20 for ncu, 60 is
better for the compile stages); `-Seconds N` (py-spy length); `-RamMap "<path to RAMMap.exe>"` (cold runs; default
`D:\Software\RAMMap\RAMMap.exe`, this laptop's copy; quote paths that contain spaces); `-Repeats N` and `-Suite <name>`
(cold runs; defaults 3 and `step1_cold` / `step2_cold`); `-Against <stage>` (compare: the stage to compare with); `-NoWarmCache`; `-Force` (skips pre-flight: dev only, the capture
is then marked "not evidence"). All of them are listed at the top of `tools\capture.ps1`.

**What one capture creates:** a new folder `results\profiles\<machine>\<stage>\resnet50\<tool>\<yyyyMMdd-HHmm>\`:

| In the folder | Commit? |
|---|---|
| `raw\` with the reports (`.nsys-rep`, `.ncu-repz`) | **no** (git-ignored; large) |
| `nsys_*.csv`, `analyze_*.csv`, `ncu_details_*.csv`: the exported numbers | yes |
| `notes.md`: commit, cache state, exact command, **Before -> after** (nsys), the numbers, top kernels, screenshot checklist, a `saw:` line for you | yes |
| your `*.png` screenshots | yes |

**Before every capture, the script:**
- **Reads all JPEGs and shards into RAM (`tools.warm_cache`).** The suites do this too, and Windows drops the files from
  RAM over time. A morning capture on a cold cache measured the NVMe instead of the pipeline: load share 37 % against
  the suite's 27 %.
- **Checks the pre-flight gate.** `tools\profile_run.py`, the program every profiler launches, refuses to start on
  battery or in the wrong power mode, because the timeline itself changes there (the load share went from 27 % to 47 %
  in a battery test).
- **Starts the training on the base interpreter through `tools\venv_exec.py`, never through `uv run`.** The venv's
  `python.exe` is only a launcher that starts the real interpreter as a child process, so a profiler would see the
  launcher. Nsight also drops the environment variable the launcher relies on, so the child would die on `import torch`.
  `profile_run.py` warms up (cuDNN autotune, compile, clocks), then runs a fixed number of steps between
  `cudaProfilerStart` and `cudaProfilerStop`. Each step is an NVTX range `step` containing `load / h2d / fwd / bwd / opt`.

Run one capture at a time.

## 4. Nsight Systems — the timeline

About 2–3 minutes per stage: cache warm-up, 45 s of training warmup, 20 profiled steps, then the exports.

### Step 1: capture

```
tools\capture.bat -Stage baseline -Tool nsys
```

What the terminal shows, in order:
1. `warm_cache: 101102 files, 7.16 GiB in …s`.
2. `capture folder: results\profiles\<machine>\baseline\resnet50\nsys\<stamp>`.
3. The nsys command, then `GPU 0: General Metrics for NVIDIA AD10x`, `Capture range started in the application.` and,
   after the 20 steps, `Capture range ended in the application.`
4. A progress bar and `Generated: …\raw\nsys.nsys-rep`.
5. Eleven `… PROCESSED` lines: the 7 `nsys stats` reports and the 4 `nsys analyze` rules.
6. The numbers block, the top-5 kernels, the **Before -> after** block (next step), `wrote …\notes.md`, and
   `Next: open …`.

Harmless messages:
- *CPU context switches trace / CPU sampling requires administrative privileges, disabling*;
- `UserWarning: Failed to find CUDA. Install CUDA Toolkit …` from Triton;
- in the GUI's diagnostics: *CUDA hardware tracing is not supported on this system. A legacy (software instrumented)
  trace was collected instead*.

<details><summary>Commands the script runs (for the viva and for debugging)</summary>

```powershell
uv run python -m tools.warm_cache
nsys profile -t cuda,nvtx,cuDNN,cublas --capture-range=cudaProfilerApi --capture-range-end=stop `
    --cuda-memory-usage=true --gpu-metrics-devices=all --force-overwrite=true -o <out>\raw\nsys `
    <base python.exe> tools/venv_exec.py -m tools.profile_run --config configs/resnet50/<stage>.toml --steps 20 --warmup-s 45
nsys stats --force-export=true --format csv `
    --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_sum,nvtx_gpu_proj_sum,cuda_kern_exec_sum `
    --output <out>\nsys <out>\raw\nsys.nsys-rep
nsys analyze --format csv --rule cuda_api_sync,cuda_memcpy_async,gpu_gaps:gap=100,gpu_time_util:threshold=101 `
    --output <out>\analyze <out>\raw\nsys.nsys-rep
# then it deletes <out>\raw\nsys.sqlite (300-900 MB; the GUI only needs the .nsys-rep)
```
`nsys analyze` runs Nsight Systems' built-in expert rules: synchronising calls, copies from pageable memory, GPU idle gaps
of 100 ms or more, and overall GPU utilisation (`threshold=101` makes it report the whole capture).
</details>

### Step 2: check the speedup, then the numbers

**First the speedup.** `notes.md` opens with **Before -> after**, in two parts.

1. **Speedup (stages suite).** This stage's median samples/s over its 5 suite runs, the previous stage's (the one its
   toml `inherits`, or the nearest one measured), the **`step x`** between them, and whether that is beyond run-to-run
   noise. This is the number that goes into the report: what this one change bought. If it says "not measured yet",
   time the stage first ([§2](#2-every-session-and-the-order-per-stage) step 1), then re-print with
   `tools\capture.bat -Stage <stage> -Tool compare`.
2. **Profile next to the previous stage.** A table of `metric | previous | this | change`: shares change in percentage
   points (pp), counts and times as a ratio (`x 0.50` = halved). The previous stage is the nearest earlier stage with an
   nsys capture, so for `final` it is stage 4b. Pass `-Against <stage>` to `-Tool compare` to pick another one.
   This part **explains** the speedup. For stage 1a, expect the load share to drop by tens of pp and the GPU idle gaps
   to disappear. It is never a speed: the profiler adds ~10 % at the baseline (873–887 ms per step profiled vs 796 ms
   in the suite), and its overhead shrinks as the kernel count drops, so ratios of profiled times would overstate the
   later stages.

Check that the two agree: a clear `step x` should come with a profile change that explains it, and the expected
direction is in [§6](#6-what-to-capture-for-each-stage)'s "Suite should show" column. A speedup with no matching
profile change, or the reverse, is worth a sentence in `notes.md`.

**Then the numbers.** Compare the printed block, also in `notes.md`, with the stage's row in
[§6](#6-what-to-capture-for-each-stage). Each line comes from one exported file:

| Printed line | Meaning | From |
|---|---|---|
| kernels per step | GPU kernels launched per training step | `nsys_cuda_gpu_kern_sum.csv` (Instances ÷ steps) |
| GPU busy | kernel time ÷ profiled time | `nsys_cuda_gpu_kern_sum.csv`, `nsys_nvtx_sum.csv` |
| GPU utilisation | Nsight's own "GPU in use" figure | `analyze_gpu_time_util_threshold=101.csv` |
| GPU idle gaps ≥ 100 ms | count and mean length of long GPU idle periods | `analyze_gpu_gaps_gap=100.csv` |
| load share | CPU time in `load` ÷ step time | `nsys_nvtx_sum.csv` |
| cudaStreamSynchronize per step | the CPU waiting for the GPU (`loss.item()`, pageable copies) | `nsys_cuda_api_sum.csv`; each call with its length in `analyze_cuda_api_sync.csv` |
| kernel launches per step, µs each | CPU cost of launching | `nsys_cuda_api_sum.csv` |
| longest kernel queue wait | how long kernels wait after launch. Hundreds of ms = the GPU is the limit; ≈ 0 with gaps = launches are the limit (what compile and CUDA graphs fix) | `nsys_cuda_kern_exec_sum.csv` |
| H2D per step | batch copy size and time | `nsys_cuda_gpu_mem_size_sum.csv`, `…_mem_time_sum.csv`; pageable copies listed in `analyze_cuda_memcpy_async.csv` |
| GPU time per step: fwd, bwd, opt, h2d | GPU-projected NVTX ranges. Backward = step − fwd − opt − h2d, because the backward kernels are launched by PyTorch's autograd thread and its projection reads ~0. From stage 1b the copy is issued under `load` on a side stream and `h2d` has no GPU work (no row in the export, counted as 0 ms); `load`'s GPU time is not subtracted because it overlaps compute and the `step` projection counts that overlap once | `nsys_nvtx_gpu_proj_sum.csv` |
| cuDNN convolutions / BatchNorm, cuBLAS | GPU time per library call type | `nsys_nvtx_gpu_proj_sum.csv` |
| top kernels | the 5 longest kernels in total; the Nsight Compute candidates | `nsys_cuda_gpu_kern_sum.csv` |

**Measured baseline (warm cache): a worked example.**
[`results/profiles/rtx3000-ada-laptop_ultra9-185h/baseline/resnet50/nsys/20261025-0938/notes.md`](../results/profiles/rtx3000-ada-laptop_ultra9-185h/baseline/resnet50/nsys/20261025-0938/notes.md)
turns these numbers into seven findings. Your baseline numbers should be close to these:
- 676 kernels and 3 syncs per step;
- H2D 38.5 MB per step (64 × 3 × 224 × 224 float32) in 6 ms;
- load share 30 % (suite: 27 %); GPU busy 69 %, utilisation 70.7 % (suite: 72 %); 19 idle gaps of ~266 ms;
- GPU time per step 622 ms: convolutions 57 %, BatchNorm 20 %, the rest ~20 %;
- forward 180 ms, backward ≈ 430 ms.

### Step 3: open the report

Nsight Systems → *File → Open* → the `raw\nsys.nsys-rep` the script printed after `Next: open`. The *Timeline View* opens.

### Step 4: expand these rows

Rows open and close with the triangles on the left. Labels below are from a capture on this laptop; the numbers in
square brackets are process and thread IDs and change every run.

| Row | Action | What it shows |
|---|---|---|
| **CPU (22)** | leave collapsed | total CPU load |
| **GPU (0000:01:00.0 – NVIDIA …) → GPU Metrics [10 kHz]** | expand. Keep *SMs Active*, *Tensor Active*, *PCIe RX Throughput*, *DRAM Read/Write Bandwidth* in view | sampled hardware counters. Baseline: *SMs Active* drops to ~0 in every gap, *Tensor Active* is flat 0 (FP32), *PCIe RX* spikes once per step (the batch copy) |
| **Processes (30) → [pid] python.exe → CUDA HW (0000:01:00.0 …)** | expand **Default stream 7**. Leave *[All Streams]*, *Stream 29* and the *Memory Usage* rows | what the GPU did: the kernel row, the memory row (HtoD copies) and an **NVTX** row with the GPU-projected `fwd` / `opt` / `h2d`. **Gaps = GPU idle.** "99.2 % Default stream 7" means almost everything runs on one stream, so copies can't overlap compute (stage 1b changes that) |
| **Threads (27) → the first [tid] python.exe** (the one with *NVTX*, *cuBLAS*, *cuDNN* and *CUDA API* rows) | keep *NVTX* and *CUDA API* in view; collapse the other threads | the main thread. *NVTX*: `profiled [≈17.7 s]` › 20 × `step` › `load` (wide), then `h2d`, `fwd`, `bwd`, `opt` (a few ms of CPU each; launches are asynchronous). *CUDA API*: the long green blocks after each `load` are `cudaStreamSynchronize`, the CPU waiting for the GPU |
| the next python.exe thread | optional | PyTorch's autograd thread, which launches the backward kernels. That's why Nsight Compute must be gated with `--profile-from-start off` (§5) |

### Step 5: zoom and take the screenshots

Take screenshots with Win + Shift + S and save them into the capture folder.
1. **`timeline_2steps.png`.** In the main thread's *NVTX* row, press on the left edge of one `step` box and drag to the
   right edge of the next one, then right-click → **Zoom into Selection**. Arrange the rows so one screenshot shows, top
   to bottom: *GPU Metrics* (SMs Active, Tensor Active, PCIe RX) → *Default stream 7* → the main thread's *NVTX* and
   *CUDA API*.
2. **The stage view from [§6](#6-what-to-capture-for-each-stage)**, named after what it shows. For the baseline it's
   **`load_gap.png`**: zoom into one `load` range. Under it the kernel row is empty and *SMs Active* is ~0, while the
   main thread's CPU-usage graph is busy (PIL decoding JPEGs).
3. **`kernels_top10.png`.** In the bottom pane, change the *Events View* drop-down to **Stats System View** and choose
   **CUDA GPU Kernel Summary**. Screenshot the first 10 rows; they match the top kernels in `notes.md`.

### Step 6: write it down

In `notes.md`, replace `saw: TODO` with one or two sentences in your own words, and tick the screenshot boxes. Click the
*N warnings, M messages* link at the top right once: it should only list the admin and legacy-trace notes from Step 1.

## 5. Nsight Compute — one kernel in depth

About 1 minute per kernel. Profile the **top 3** kernels of a stage, one report each.

### Step 1: pick the kernels

```
tools\capture.bat -Stage baseline -Tool ncu
```
Without `-Kernels`, nothing is profiled. The script prints the top 5 kernels of the stage's latest nsys capture and the
rule for turning names into stems. ncu matches the stem anywhere in the **full name nsys shows**:
- Use letters, digits and `_` only.
- Leave out tile sizes and layouts (`128x64`, `_nn`): cuDNN autotuning (stage 3a onwards) can pick a different tile between runs.
- For templated kernels, take the part that names the operation: `CUDAFunctor_add`, not `vectorized_elementwise_kernel`,
  which matches every element-wise kernel.
- For Triton kernels (compile stages), drop the trailing number.
- A stem matches every template instance, and ncu profiles only the **first** matching launch after profiling starts.
  `wgrad_alg0_engine` has four instances in ResNet-50 (`<128, 5, 5, …>` 8.1 % of GPU time, `<128, 6, 8, …>` 4.7 %, …);
  the report got `<128, 6, 8, …>`, the first to run in backward, not the largest. Check the kernel name at the top of
  each report against the nsys row you meant, and read it as "a kernel of that family".

| Name in nsys (real names from the baseline) | Stem |
|---|---|
| `void wgrad_alg0_engine<float, (int)128, …>(…)` | `wgrad_alg0_engine` |
| `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, …>` | `CUDAFunctor_add` |
| `void cudnn::detail::dgrad_engine<float, (int)512, …>(…)` | `dgrad_engine` |
| `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` | `ampere_scudnn` |
| BF16 stages: `ampere_bf16_s1688gemm_…` | `ampere_bf16_s1688gemm` |
| compile stages: `triton_…_fused_…_<n>` | the name without `_<n>` |

### Step 2: capture

```
tools\capture.bat -Stage baseline -Tool ncu -Kernels wgrad_alg0_engine,CUDAFunctor_add,dgrad_engine,ampere_scudnn
```

The baseline list adds the forward convolution (`ampere_scudnn`) as a 4th kernel, so later stages have a forward kernel to
compare against.

What the terminal shows, per kernel:
- the ncu command;
- `==PROF== Connected to process …`, then `==PROF== Profiling "<kernel name>": …`;
- `==PROF== Report: …\raw\ncu_<i>.ncu-repz`.

At the end comes a table: SM %, Memory %, Tensor (All) %, FMA %, achieved occupancy per kernel. It's also written to
`notes.md`.

- **Harmless:** *Backing up device memory in system memory. Kernel replay might be slow.*
- **Compile stages (4b, final):** add `-WarmupS 60`.
- **A warning "no report for '<stem>'"** means nothing matched. ncu printed every kernel name it saw just above; pick a
  stem from that list.

<details><summary>Commands the script runs, per kernel</summary>

```powershell
ncu --profile-from-start off --kernel-name-base demangled -k "regex:<stem>" --launch-count 1 --set full `
    --target-processes all --force-overwrite -o <out>\raw\ncu_<i> `
    <base python.exe> tools/venv_exec.py -m tools.profile_run --config configs/resnet50/<stage>.toml --steps 3 --warmup-s 20
ncu --import <out>\raw\ncu_<i>.ncu-repz --page details --csv    # saved as <out>\ncu_details_<i>.csv
ncu --import <out>\raw\ncu_<i>.ncu-repz --page raw --csv        # read for the pipe numbers, not saved
```
`--profile-from-start off` makes ncu profile only between `cudaProfilerStart` and `cudaProfilerStop` (the 3 steady-state
steps), **on every thread**. An NVTX range filter (`--nvtx-include "profiled/"`) would silently skip every backward kernel,
because NVTX ranges are per thread and autograd launches the backward kernels on its own thread. Two of the three top
baseline kernels are backward kernels.
</details>

### Step 3: open the Nsight Compute report

Nsight Compute → *File → Open* → `raw\ncu_1.ncu-repz`. Use the page selector at the top of the report (*Summary*,
*Details*, *Source*, *Raw* …) and pick **Details**. Sections are collapsed until you click their header.

### Step 4: read the sections

| Section (as labelled in the GUI) | What to read | What it tells you | Baseline `wgrad_alg0_engine` (measured) |
|---|---|---|---|
| **GPU Speed Of Light Throughput** → *GPU Throughput Chart* | the *Compute (SM)* and *Memory* bars | whichever is near its limit decides it: compute-bound or memory-bound | SM 52 %, Memory 65 % |
| **GPU Speed Of Light Roofline Chart (Overview)**; **… Hierarchical Roofline Chart (Single Precision)** for FP32 kernels, **(Tensor Core)** for TF32/BF16 | hover over the dot: arithmetic intensity (FLOP/byte) and performance (FLOP/s) | where the kernel sits against the compute and memory roofs | convolutions sit right (high intensity), `CUDAFunctor_add` far left |
| **Compute Workload Analysis** → *Pipe Utilization* | the **FMA** bar and the **Tensor (All)** bar | FMA = FP32 work on the CUDA cores; Tensor (All) = tensor cores | FMA ~42 %, Tensor (All) 0 %: real FP32 |
| **Memory Workload Analysis** → *Memory Chart* | the DRAM traffic and the L1/L2 hit rates | why a memory-bound kernel is slow | high for `CUDAFunctor_add` |
| **Occupancy** | *Theoretical Occupancy* vs *Achieved Occupancy* | how well the GPU can hide latency | achieved ~33 % |

Exact numbers: on the **Raw** page, search `pipe_tensor_cycles_active` and `pipe_fma_cycles_active`. The script's table uses
the `…pct_of_peak_sustained_elapsed` versions, the same as the *Pipe Utilization (Elapsed Cycles)* bars.

**FLOPs of the profiled launch, from the command line** (cmd, repo root; the roofline dot's numbers):
```
for %i in (1 2 3) do "C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.3.1\target\windows-desktop-win7-x64\ncu.exe" --import results\profiles\<stage>\resnet50\ncu\<stamp>\raw\ncu_%i.ncu-repz --page raw --csv --metrics gpu__time_duration.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,dram__bytes.sum
```
FP32 FLOPs = 2 × FFMA + FADD + FMUL; FLOP/s = FLOPs ÷ duration (at ncu's locked clock); arithmetic intensity = FLOPs ÷
DRAM bytes. These cover one launch (one layer's shape), not a step: the per-step FLOPs are the suite's `flops_per_step`.
From 3b on, tensor-core work is not in these FP32 counters: read the *(Tensor Core)* roofline chart.

### Step 5: screenshots

Per kernel `<i>`, saved into the capture folder: `sol_<i>.png` (the throughput chart), `roofline_<i>.png` and `pipes_<i>.png`.

### Step 6: before vs after (later stages)

Open the baseline report and click **Add Baseline**. Then open the later stage's report for the same kernel family. Every
metric now shows the change, and both dots appear on the roofline.

### Step 7: write it down

Replace `saw: TODO` in the ncu `notes.md`.

**Caveats:**
- ncu locks the clocks at base frequency and replays each kernel many times, so its durations are not training durations.
  Use percentages, ratios and roofline placement.
- ncu's roofline uses the GPU's spec peaks. At its 50 W limit this laptop actually reaches FP32 8.95, TF32 22.3 and
  BF16 43.5 TFLOPS and 227 GB/s DRAM (`results/machine/<machine>/ceilings.json`, `results/figures/<machine>/machine_roofline.png`).
  Quote kernel performance as a % of those.

## 6. What to capture for each stage

Each stage changes one thing (the header comment of its config file says what). Profile the stages in order and compare
each capture with the previous stage's. "nsys" means `tools\capture.bat -Stage <stage> -Tool nsys`, "ncu ×3" the two ncu
steps of §5. **Suite should show** is the *expected* effect on the timing (from what the change does and the baseline
profile): hold the measured `step x` (§2 step 2) against it, and say in `notes.md` when they disagree.

| Stage | Suite should show (expected; check against `step x`) | Capture | Look at | Profile should show | Record in notes.md |
|---|---|---|---|---|---|
| `baseline` | the reference: ~80 img/s, data-wait ~27 % (Step 1). Drift check: the new baseline should agree within ~2–3 % (RUNBOOK §3) | nsys, ncu ×3, RAMMap [§7a](#7-rammap--what-sits-in-ram-and-cold-cache-runs), py-spy [§8](#8-py-spy--where-the-loaders-cpu-time-goes) | two-step zoom: main-thread `load` against the CUDA HW row; CUDA API row; memcpy row | the GPU is idle while `load` decodes JPEGs on the main thread (suite: 27 % of the step); 3 `cudaStreamSynchronize` per step (`loss.item()` + pageable copies); pageable H2D 38.5 MB/step; FP32 kernels, tensor pipe 0 % | load share, GPU busy %, kernels/step, syncs/step, H2D MB/step, top-3 kernels + Time % |
| `stage1a_workers` | clearly faster: data-wait drops as decoding moves into worker processes | nsys | two-step zoom | `load` shrinks to a short wait for a batch the workers already decoded; the GPU gaps shrink | `step x`; load share, GPU busy % |
| `stage1b_prefetch` | a small gain at most: data-wait → ~0, the copy hidden behind compute: step ≈ GPU time (`step_ms_p50` − `gpu_step_ms_p50` ≈ 1 ms, `gpu_span_frac` ≈ 0.998). "Within noise" is plausible if 1a already hid the loading | nsys | CUDA HW memcpy row against the kernel row; GPU Metrics *Async Copy Engine Active* against *SMs Active*; zoom to one step boundary | the H2D copy of the next batch runs on a second stream **while** the current step's kernels run (overlap): *SMs Active* has no gap where *Async Copy Engine Active* lights up; what remains at the boundary is the < 1 ms `loss.item()` round trip (3a's target). In `notes.md` GPU busy rises (98.2 → 99.1 %) and GPU utilisation can exceed 100 % (nsys adds copy time to kernel time: > 100 % only with overlap). A ~6 ms gap with the copy inside it means the copy is serialised (the 2026-11-10 capture; QA_resnet50.md stage 1b). Pinned source memory; syncs/step should drop to the one from `loss.item()` | `step x`; overlap screenshot; syncs/step; GPU busy % |
| `stage2a_uint8_gpu` | samples/s about the same or slightly up; `cpu_core_s_per_sample` and `h2d_ms_mean` down (4× fewer bytes, normalising moves to the GPU) | nsys | the H2D line; kernel summary | H2D MB/step ÷ 4 (38.5 → 9.6); a small cast + normalise kernel appears on the GPU | `step x`; H2D MB/step |
| `stage2b_shards` | warm cache: about the same samples/s with less CPU per image; cold cache: much faster (§7b) | RAMMap cold runs [§7b](#7-rammap--what-sits-in-ram-and-cold-cache-runs) (nsys optional) | — | per-file JPEGs vs pre-resized shards read from a cold NVMe. This is a timing result, not a profile | `step x` (warm); cold vs warm img/s (from `analysis.tables`) |
| `stage3a_nosync` | a clear gain (RTX 4060 laptop, 2026-11-16: 1.10x), almost all from `cudnn_benchmark`: `bwd_ms_mean` down (~378 → 328 ms), `fwd_ms_mean` / `opt_ms_mean` unchanged. Dropping the sync is worth only ~1 ms per step once 1b hides the copy (`gpu_span_frac` 0.998 → 0.9999). `step_ms_cv` rises (~10 %): `step_ms` is host time between step starts, which jitters once the CPU runs ahead; `gpu_step_ms_p50` and run-to-run CV stay steady | nsys | CUDA API row; zoom out to all 20 steps; Stats System View → CUDA GPU Kernel Summary, next to the previous stage's | the per-step `cudaStreamSynchronize` is gone; the CPU launches the next step while the GPU is still busy (launches block once the queue is full); no gaps in CUDA HW. The kernel summary changes: the generic backward kernels `wgrad_alg0_engine` / `dgrad_engine` (top two in 2b) shrink, replaced by `wgrad_alg1_engine`, split-K `scudnn`, `sgemm`, Winograd; cuDNN convolution ms per step down ~14 %, kernels/step up (679 → 716). Do not read *GPU ms per step (projected)* or *backward ms* in `notes.md` / `compare.md` from here on: with the CPU ahead, the projected NVTX ranges overlap earlier steps' kernels (1,200 ms "per step"); use the suite's CUDA-event phases | `step x`; syncs/step, GPU busy %; top-5 kernels before → after; cuDNN conv ms |
| `stage3b_tf32` | faster: `fwd_ms_mean` / `bwd_ms_mean` down (TF32 tensor cores for convolutions and GEMMs) | ncu ×3 (kernel names from its nsys run or the 3a one) | Compute Workload Analysis → Pipe Utilization | convolution/GEMM kernels switch to tensor-core variants; Tensor (All) > 0 | `step x`; tensor %, FMA %, AI + FLOP/s of the top kernel |
| `stage3c_bf16` | the largest compute gain, but well below 2×: only ~60 % of the baseline GPU time is convolutions/GEMMs; BatchNorm and element-wise kernels stay memory-bound | nsys, ncu ×3 | kernel summary; GPU Metrics *Tensor Active* | BF16 kernels; new autocast cast kernels. The time share of convolutions vs element-wise + cast kernels is the input for "why ~1.8× and not 2×" | `step x`; time share: top conv kernels vs element-wise + cast; tensor pipe % |
| `stage4a_channels_last` | faster: `fwd_ms_mean` / `bwd_ms_mean` down (no layout transposes) | nsys | kernel summary, search `nchwToNhwc` / `nhwcToNchw` | the NCHW↔NHWC transpose kernels around the tensor-core convolutions disappear | `step x`; transpose-kernel time, 3c vs 4a |
| `stage4b_compile` | faster steps; `first_step_s` much longer (the compile, excluded from the timed window) | nsys (`-WarmupS 120` if the suite hasn't run) | kernel summary; two-step zoom | `triton_` fused kernels replace many small element-wise kernels; kernels/step drops; fewer launch gaps | `step x`; kernels/step (3c → 4a → 4b) |
| `final` (= `stage4c_fused_opt`) | a small gain: `opt_ms_mean` down | nsys, ncu ×3 | GPU-projected `opt` range | the optimizer's many launches collapse into a few fused kernels. This is also the **"after" set**: the same screenshots as the baseline | `step x`; `opt` GPU time, kernels/step; ncu *Add Baseline* against the baseline; `-Tool compare -Against baseline` for the whole ladder |

`final.toml` has exactly the settings of `stage4c_fused_opt.toml`: the suite times it as `stage4c_fused_opt`; profile it
once, as `-Stage final` (its Before -> after uses the `stage4c_fused_opt` runs).

## 7. RAMMap — what sits in RAM, and cold-cache runs

Food-101 (5 GB of JPEGs, plus 2.4 GB of shards) fits in the Windows file cache (64 GB RAM). After one pass, every "disk"
read is really a RAM read. RAMMap shows this, and it empties the cache for cold runs.

**(a) Show that "warm" means RAM (one screenshot)**
1. `uv run python -m tools.warm_cache` (or do this right after any capture: the script has just warmed the cache).
2. Start `D:\Software\RAMMap\RAMMap.exe` **as administrator** (right-click → *Run as administrator*).
3. *File Summary* tab → click the **Standby** column header to sort. The Food-101 files (`…\data\food-101\…`) are at the top
   with their MB in Standby. Screenshot → `results\profiles\<machine>\baseline\resnet50\rammap\<yyyyMMdd-HHmm>\standby.png`.
4. *Empty → Empty Standby List*, then *File → Refresh* (F5): they're gone. That's what a cold run starts from.

**(b) Cold-cache timing** (stall ladder S3 / storage tier "cold NVMe"). This is a **benchmark**, so the pre-flight rules apply.
1. Open an **elevated** window: Start → type `cmd` or `PowerShell` → *Run as administrator*. Then
   `cd /d "D:\iitb\Sem3- HPC\hpc_project"` in cmd, or `cd "D:\iitb\Sem3- HPC\hpc_project"` in PowerShell.
2. Run, with `-RamMap` pointing at your copy of `RAMMap.exe` (on this laptop `D:\Software\RAMMap\RAMMap.exe`, which is
   also the default):
   ```
   tools\capture.bat -Stage baseline -Tool cold -RamMap "D:\Software\RAMMap\RAMMap.exe"
   ```
   For each of the 3 repeats it empties the standby list (RAMMap `-Et`, the same as *Empty → Empty Standby List*), waits
   5 s, then runs one bench repeat with `run.cache_state=cold` into `results\raw\<machine>\step1_cold.csv`. At the end it prints
   `analysis.tables --suite step1_cold`. Takes ~15 min. A wrong path stops it at once with `RAMMap not found at …`.
   The data stays in `results\raw\<machine>\` (suite CSV and `runs\<run_id>\`), where `analysis.tables` and `query_results`
   read it. It also writes `results\profiles\<machine>\<stage>\resnet50\cold\<yyyyMMdd-HHmm>\notes.md` next to the other
   captures: commit, pre-flight, status, the RAMMap command, the run IDs, the `analysis.tables` table printed in the terminal and a `query_results` summary. It writes this
   file even when a repeat fails, and then marks the run as failed.
3. Optional, the shards: `tools\capture.bat -Stage stage2b_shards -Tool cold -RamMap "D:\Software\RAMMap\RAMMap.exe"`,
   which writes `results\raw\<machine>\step2_cold.csv`.
4. Compare with the warm rows: `uv run python -m analysis.tables` (suite `stages`).

Run each cold suite once: running it again adds a second set of repeats 0–2.

## 8. py-spy — where the loader's CPU time goes

This is optional and baseline-only (plus `stage1a_workers` to see the work move into the workers). It answers *decode vs
crop/resize vs to-tensor vs normalise*. Nsight Systems can't answer that here: its Python sampling (`--python-sampling`)
records nothing on Windows without an elevated shell.

```
tools\capture.bat -Stage baseline -Tool pyspy
```
The script starts a training, waits 45 s for it to reach steady state, attaches py-spy for 30 s (`--subprocesses`, so the
DataLoader workers are included), then waits for the training to end. Then open `flamegraph.svg` from the capture folder
in a browser (click to zoom, Ctrl+F to search):
- **Baseline:** loading runs inside the main process: `next_batch` → `__getitem__` → PIL decode, RandomResizedCrop, ToTensor, Normalize.
- **Stage 1a:** the same work sits under the DataLoader worker processes (`_worker_loop`).

Record the share of samples in decode / crop+resize / to-tensor / normalise in `notes.md`.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| cmd: *The system cannot find the file specified*; PowerShell: *The '<' operator is reserved for future use* | A `<stage>` placeholder was typed literally. Replace it with the stage name, e.g. `-Stage baseline`. |
| `running scripts is disabled on this system` | You ran `tools\capture.ps1` directly. Use `tools\capture.bat`. |
| `ERROR: no config configs/resnet50/<x>.toml` | Typo in `-Stage`. The message lists the valid names. |
| `hpc.env.PreflightError: Pre-flight failed: …`, then `ERROR: no report was written` | Plug in AC, set Power mode = Best performance, check with `uv run python -m hpc.env --preflight`. |
| `ERROR: no report was written` without a pre-flight error | The training itself failed. Run it without a profiler to see why: `uv run python -m tools.profile_run --config configs/resnet50/<stage>.toml --steps 3 --warmup-s 10`. |
| Compile stages (4b, 4c, final): `InductorError: ImportError: DLL load failed while importing cuda_utils: An Application Control policy has blocked this file` | Smart App Control blocks the launcher DLL Triton builds at run time (`%USERPROFILE%\.cache\hpc-train-opt\triton\…\cuda_utils….pyd`), so every `torch.compile` stage fails, suites included. Check in Event Viewer → Applications and Services Logs → Microsoft → Windows → CodeIntegrity → Operational (event 3077). No code change gets past it (Triton must build a fresh DLL); **only turning Smart App Control off does** (Windows Security → App & browser control → Smart App Control settings). Read the dialog first: on many Windows 11 builds it can't be turned back on without resetting Windows. This is your call. Status 2026-10-25: it is On, so stages 4b, 4c and final fail. |
| ncu prints `ERR_NVGPUCTRPERM` | GPU performance counters not enabled for all users: [§1](#1-once-per-machine). |
| `WARNING: no report for '<stem>'` | The stem matched nothing. Pick one from the list ncu printed. From stage 3a on (autotuning), use a shorter stem. |
| Compile stages: long CPU-only stretches or a huge first step in the capture | Cold Inductor cache. Run the stage's suite first, or pass `-WarmupS 120` (nsys) / `-WarmupS 60` (ncu). |
| `tools\capture.bat -Tool cold` says it needs an elevated window | Open cmd or PowerShell with *Run as administrator* ([§7b](#7-rammap--what-sits-in-ram-and-cold-cache-runs)). |
| `torch.compile` errors after a driver or PyTorch update | Delete `%USERPROFILE%\.cache\hpc-train-opt\` (Inductor + Triton caches) and rerun. |
| The profiled run is slower than the suite | Expected (profiler overhead). Never quote it. |
| Want to see what the script will do without running it | Add `-DryRun`. |

**Time budget:**

| Task | Time |
|---|---|
| nsys | ~2–3 min per stage, ≈ 30 min for all 11 (compile stages take longer) |
| ncu ×3 for baseline, 3b, 3c and final | ≈ 15 min |
| RAMMap cold runs | ≈ 15 min per config |
| py-spy | ≈ 5 min |
| **Total** | **≈ 1–1.5 h** |

---

## Appendix: what replaced the old Python tools

Profiling used to be scripted in Python (`tools/profile.py`). Everything Nsight or RAMMap shows directly was removed from
the Python code. What stays:
- the launch target (`tools/profile_run.py`, `tools/venv_exec.py`);
- a thin wrapper that runs the Nsight / py-spy / RAMMap commands and reads Nsight's own CSV exports (`tools\capture.bat`);
- the timing side: suites, per-phase timers, telemetry, microbenchmarks, tables and figures. Nsight doesn't produce those.

| Removed | What it did | Get it now |
|---|---|---|
| `tools/profile.py --tool nsys` | nsys capture of 20 steady-state steps + `nsys stats` CSVs in a time-stamped folder | `tools\capture.bat -Tool nsys` ([§4](#4-nsight-systems--the-timeline)); read the report in the Nsight Systems GUI |
| `tools/profile.py --tool ncu` | picked the top-3 kernels from the latest nsys summary, built name regexes, one ncu pass each, exported CSVs | `tools\capture.bat -Tool ncu` lists the kernels, then `-Kernels …` ([§5](#5-nsight-compute--one-kernel-in-depth)). The old version filtered on the NVTX range `profiled/`, which silently skipped every backward kernel (autograd thread); `--profile-from-start off` fixes that |
| `tools/profile.py --tool torch`, `profile_run.py --torch-profiler`, HTA | Perfetto trace, top kernel/op tables, GPU idle %, share of idle that is host-wait | Nsight Systems: gaps in CUDA HW = GPU idle; the main-thread `load` range above them = host wait; the `gpu_gaps` and `gpu_time_util` rules; *CUDA GPU Kernel Summary* = top kernels. The committed baseline torch/HTA results in `results/profiles/<machine>/baseline/` stay as data |
| `tools/profile.py --tool bench` | N timed runs of one config → `results/raw/<machine>/variants.csv` | not a profiler: the suites contain every stage; for an ad-hoc run, `uv run python -m hpc.train --config <cfg> --mode bench --suite <name> --repeat <r>` |
| `tools/profile.py --tool pyspy` | py-spy flamegraph, launched under py-spy (start-up included) | `tools\capture.bat -Tool pyspy`: py-spy **attached** to a running training (steady state only, [§8](#8-py-spy--where-the-loaders-cpu-time-goes)) |
| `analysis/compare.py` | baseline vs final: bench medians + "profile facts" (HTA idle %, top-3 nsys kernels, kernels launched) | bench half: `uv run python -m analysis.tables` (suite `stages`: `step x` per change and `vs baseline`, each model against its own baseline); profile facts: the numbers in each capture's `notes.md` |
| `analysis/ncu.py` | from the ncu raw export: tensor + SIMT FLOPs, DRAM bytes, arithmetic intensity, achieved TFLOPS, tensor pipe %, SM/DRAM speed-of-light % | Nsight Compute Details page: Speed Of Light, Roofline charts (hover a point), Compute Workload Analysis; the script's per-kernel table |
| `analysis/plots.py` `fig_kernel_roofline` | baseline and final kernels on the measured roofline | Nsight Compute roofline with *Add Baseline* (screenshot); measured ceilings in `results/figures/<machine>/machine_roofline.png` |
| `tools/cold_cache_run.ps1` | elevated: empty the standby list, then one cold bench repeat, ×3 | `tools\capture.bat -Tool cold -RamMap <path>` ([§7b](#7-rammap--what-sits-in-ram-and-cold-cache-runs)) |
