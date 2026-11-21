# Profiling guide — BERT

How to profile every BERT stage with **Nsight Systems** (timeline) and **Nsight Compute** (one kernel in depth). One
command per capture: `tools\capture.bat -Model bert …`. ResNet-50 has its own guide, with the full worked example:
[GUIDE_resnet50.md](GUIDE_resnet50.md). What the views and numbers *mean* in the course's terms (reading method,
formulas, traps, each stage's concept): [PROFILING_CONCEPTS.md](PROFILING_CONCEPTS.md).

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

> **Status (checked 2026-10-25): BERT doesn't start on this laptop, and no `torch.compile` stage runs for either model.**
> Smart App Control (Windows Security) is **On** and blocks unsigned DLLs:
> - pyarrow's `arrow_acero.dll` and `parquet.dll`. `datasets` needs them, so every BERT config fails with
>   *ImportError … An Application Control policy has blocked this file*.
> - Triton's launcher `cuda_utils.cp312-win_amd64.pyd`, which Triton builds at run time in
>   `%USERPROFILE%\.cache\hpc-train-opt\triton\`. Every compile stage (4b, 4c, final, and the compiled matrix cells)
>   fails with *InductorError: ImportError: DLL load failed while importing cuda_utils*.
>
> This affects the suites too, not only profiling. See [§8](#8-troubleshooting) before starting.

Contents: [1 Once per machine](#1-once-per-machine) · [2 Every session, and the order per stage](#2-every-session-and-the-order-per-stage) ·
[3 The capture script](#3-the-capture-script) · [4 Nsight Systems](#4-nsight-systems--the-timeline) ·
[5 Nsight Compute](#5-nsight-compute--one-kernel-in-depth) · [6 What to capture per stage](#6-what-to-capture-for-each-stage) ·
[7 Counting recompiles (stage 5a)](#7-counting-recompiles-stage-5a) · [8 Troubleshooting](#8-troubleshooting) ·
[Appendix](#appendix-what-replaced-the-old-python-tools)

---

## 1. Once per machine

| What | How |
|---|---|
| Nsight Systems + Nsight Compute | Installed on this laptop: Nsight Systems 2026.5.1, Nsight Compute 2026.3.1 (`C:\Program Files\NVIDIA Corporation\`). The script finds them itself. |
| GPU performance counters (needed by Nsight Compute) | NVIDIA Control Panel, **run as administrator** → Desktop → *Enable Developer Settings*; Developer → *Manage GPU Performance Counters* → *Allow access to the GPU performance counters to all users*. |

## 2. Every session, and the order per stage

**Every session**
1. Laptop on **AC**, Windows *Power mode = Best performance*, **nothing else running**.
2. Open a terminal at the repo root. cmd and PowerShell both work: the script is started through a `.bat`.
3. `uv run python -m hpc.env --preflight` should show `"preflight_failures": ""`.

**Per stage**, in the order of [§6](#6-what-to-capture-for-each-stage) (each stage right after the one it inherits). `<stage>` below is a placeholder: type the stage's
name instead (`baseline` or `stage2a_pretokenized`), without the angle brackets.

| Step | Do | Details |
|---|---|---|
| 1 | **Time it**: `uv run python -m hpc.bench --suite stages --only bert/<stage>` (5 runs, ~10 min). It also fills the compile cache for stages 4b onwards | [RUNBOOK §3](RUNBOOK.md#3-the-stages-suite-every-stage-one-at-a-time--10-min-per-stage-354-h-for-all-21) |
| 2 | **What did it buy?** `uv run python -m analysis.tables --stage bert/<stage>`: its `step x` over the stage before it (samples/s, plus useful tokens/s), and whether that is beyond run-to-run noise. Compare with the stage's "suite should show" in §6. **How long did a step take?** `uv run python -m tools.query_results --suite stages --config bert/<stage> --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s useful_tokens_per_s` (below). **Figures for the analysis PDF**: `uv run python -m analysis.stage_figures bert/<stage>` (rerun after step 3 to get the per-library kernel panel; RUNBOOK §3 item 4) | §4 step 2 |
| 3 | `tools\capture.bat -Model bert -Stage <stage> -Tool nsys` | [§4](#4-nsight-systems--the-timeline) step 1 |
| 4 | Read `notes.md` top-down: **Before -> after** (that speedup, then the profile next to the previous stage's), then the stage's numbers | §4 step 2 |
| 5 | Nsight Systems GUI: expand the rows, take 3 screenshots, write `saw:` in `notes.md` | §4 steps 3–6 |
| 6 | If §6 lists ncu: `tools\capture.bat -Model bert -Stage <stage> -Tool ncu` (lists the kernels), then again with `-Kernels …` | [§5](#5-nsight-compute--one-kernel-in-depth) steps 1–2 |
| 7 | Nsight Compute GUI: read the sections, screenshots, `saw:`; **Add Baseline** with the previous stage's report | §5 steps 3–7 |
| 8 | Stages 5a and final: count recompiles | [§7](#7-counting-recompiles-stage-5a) |
| 9 | Commit the capture folder (`raw\` is git-ignored automatically) and `results/raw/<machine>/stages.csv` | `git add results` |

You can also time all stages at once overnight (`uv run python -m hpc.bench --suite stages`) and then profile them one
by one: steps 2–9 per stage.

**Reading the timing of one stage** (step 2):
```
uv run python -m tools.query_results --suite stages --config bert/<stage> --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s useful_tokens_per_s
```
One row per run (5 runs), then a summary line.
- **Within one run (each row):** each run times ~100 consecutive steps in a 60 s window.
  - `step_ms_mean`: the average wall-clock time per step (data wait, copy, forward, backward, optimizer, sync).
  - `step_ms_p50`: the median step.
  - `step_ms_p95`: 1 step in 20 was slower than this.
  - `step_ms_cv`: how much steps vary within the run (std ÷ mean).
- **Across the 5 runs (the summary line):** the mean of the first column listed, with its min, max and cv. The std is
  cv × mean. Example, the ResNet-50 baseline of 10 Nov: mean 810.9 ms, cv 0.030, so std ≈ 24 ms.
  For 5a/5b the step time varies with the batch's sequence length, so a higher `step_ms_cv` is expected there.
- **Speedups use the median samples/s** (`analysis.tables`), which one odd run can't drag.
- **A run that stands out** (much slower, a high `step_ms_p95`): add `cpu_pct_mean disk_read_mbps_mean power_limit_mean_w
  gpu_step_ms_mean` to `--cols`. Higher CPU % or disk reads with a normal GPU time means something else ran on the laptop:
  delete that row and re-run the same `--only` command (RUNBOOK §9). A lower power limit (35–37 W instead of ~40) is
  Dynamic Boost: normal, not a fault.


## 3. The capture script

`tools\capture.bat` starts `tools\capture.ps1`. The `.bat` is there because this machine blocks running `.ps1` files
directly; it also means the commands are the same in cmd and in PowerShell. For BERT, always pass `-Model bert`.

| Command | What it does |
|---|---|
| `tools\capture.bat -Model bert -Stage baseline -Tool nsys` | Nsight Systems capture of 20 steady-state steps, exports, numbers, `notes.md` |
| `tools\capture.bat -Model bert -Stage baseline -Tool ncu` | lists the top kernels of the stage's latest nsys capture (no profiling) |
| `tools\capture.bat -Model bert -Stage baseline -Tool ncu -Kernels ampere_sgemm_64x64_nn,ampere_sgemm_128x64_tn,cutlass_80_simt_sgemm` | one Nsight Compute report per kernel, numbers, `notes.md` |
| `tools\capture.bat -Model bert -Stage stage5a_dynamic_pad -Tool recompiles` | counts `torch.compile` recompiles (no profiler; §7) |
| `tools\capture.bat -Tool summary -Path <capture folder>` | prints the numbers of an existing nsys or ncu capture again |
| `tools\capture.bat -Model bert -Stage stage3c_bf16 -Tool compare` | prints "Before -> after" for the stage's latest nsys capture: its speedup from the suite, and its profile next to the nearest earlier stage with an nsys capture (no profiling), and saves it as `compare.md` in that capture folder (`compare_vs_<stage>.md` with `-Against`) |
| `tools\capture.bat -Model bert -Stage final -Tool compare -Against baseline` | the same against a stage of your choice: here, the whole ladder |
| add `-DryRun` | prints every command it would run, runs nothing |

Options: `-Steps N` (default 20 for nsys, 3 for ncu); `-WarmupS N` (default 45 for nsys, 20 for ncu, 60 is better for the
compile stages); `-Against <stage>` (compare: the stage to compare with); `-Force` (skips pre-flight: dev only, the capture is then marked "not evidence"). All of them are listed
at the top of `tools\capture.ps1`. The cache warm-up the script runs for ResNet-50 is skipped for BERT.

**What one capture creates:** a new folder `results\profiles\<machine>\<stage>\bert\<tool>\<yyyyMMdd-HHmm>\`. It holds `raw\` (the
reports, git-ignored), the exported `nsys_*.csv` / `analyze_*.csv` / `ncu_details_*.csv` files, and `notes.md` (commit,
exact command, the numbers, top kernels, screenshot checklist, a `saw:` line for you). Your screenshots go there too.

**How the training is started, and why:** [GUIDE_resnet50.md §3](GUIDE_resnet50.md#3-the-capture-script). In short:
- `tools\profile_run.py` refuses to start when the pre-flight gate fails;
- it runs on the base interpreter through `tools\venv_exec.py`, never through `uv run`;
- it warms up, then runs a fixed number of steps between `cudaProfilerStart` and `cudaProfilerStop`. Each step is an NVTX
  range `step` containing `load / h2d / fwd / bwd / opt`.

## 4. Nsight Systems — the timeline

About 2 minutes per stage: 45 s of warmup, 20 profiled steps, then the exports.

### Step 1: capture

```
tools\capture.bat -Model bert -Stage baseline -Tool nsys
```

What the terminal shows, in order:
1. `capture folder: results\profiles\<machine>\baseline\bert\nsys\<stamp>`.
2. The nsys command, `GPU 0: General Metrics for NVIDIA AD10x`, `Capture range started in the application.` and, after
   the 20 steps, `Capture range ended in the application.`
3. `Generated: …\raw\nsys.nsys-rep`.
4. Eleven `… PROCESSED` lines.
5. The numbers block, the top-5 kernels, `wrote …\notes.md`, and `Next: open …`.

The harmless messages are the same as for ResNet ([GUIDE_resnet50.md §4](GUIDE_resnet50.md#4-nsight-systems--the-timeline), Step 1).

<details><summary>Commands the script runs (for the viva and for debugging)</summary>

```powershell
nsys profile -t cuda,nvtx,cuDNN,cublas --capture-range=cudaProfilerApi --capture-range-end=stop `
    --cuda-memory-usage=true --gpu-metrics-devices=all --force-overwrite=true -o <out>\raw\nsys `
    <base python.exe> tools/venv_exec.py -m tools.profile_run --config configs/bert/<stage>.toml --steps 20 --warmup-s 45
nsys stats --force-export=true --format csv `
    --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_sum,nvtx_gpu_proj_sum,cuda_kern_exec_sum `
    --output <out>\nsys <out>\raw\nsys.nsys-rep
nsys analyze --format csv --rule cuda_api_sync,cuda_memcpy_async,gpu_gaps:gap=100,gpu_time_util:threshold=101 `
    --output <out>\analyze <out>\raw\nsys.nsys-rep
# then it deletes <out>\raw\nsys.sqlite (the GUI only needs the .nsys-rep)
```
</details>

### Step 2: check the speedup, then the numbers

`notes.md` opens with **Before -> after**: the stage's `step x` from the suite (samples/s and useful tokens/s, over the
stage it inherits), then its profile next to the previous profiled stage's. How to read both, and why the speed only
comes from the suite: [GUIDE_resnet50.md §4, Step 2](GUIDE_resnet50.md#step-2-check-the-speedup-then-the-numbers).
BERT 5a and 5b are alternatives: each is compared with 4c, not with each other.

Every printed number, and the file it comes from, is explained there too. What differs for BERT:
- **GPU idle gaps ≥ 100 ms**: expect `none`. Loading takes a few ms per step, not hundreds.
- **load share**: expect ~1 % (the suite's data-wait in Step 1 was 1.4 %).
- **H2D per step**: token ids, attention masks and labels. Small, so the copies don't matter.
- **cuBLAS (GEMMs)**: the big line. BERT is GEMM-dominated (attention projections, feed-forward, classifier), and has
  no cuDNN convolutions.
- **GPU time per step**: forward, backward (step − fwd − opt − h2d) and optimizer. AdamW is a much larger share than
  SGD was for ResNet.

### Step 3: open the report

Nsight Systems → *File → Open* → the `raw\nsys.nsys-rep` the script printed after `Next: open`.

### Step 4: expand these rows

The row names are the same as for ResNet; see the table in [GUIDE_resnet50.md §4, Step 4](GUIDE_resnet50.md#step-4-expand-these-rows).
What to expect in the BERT baseline:

| Row | What it should show |
|---|---|
| **GPU → GPU Metrics [10 kHz]** | *SMs Active* high almost all the time (the GPU is not starved). *Tensor Active* flat 0 (FP32) until stage 3b |
| **Processes → python.exe → CUDA HW → the default stream** | a dense kernel row with only short gaps; the projected *NVTX* row with `fwd`, `opt`, `h2d` |
| **Threads → the main python.exe thread** | *NVTX*: `profiled` › 20 × `step` › a thin `load` and the phases. *cuBLAS*: the GEMM calls. *CUDA API*: one long `cudaStreamSynchronize` per step (`loss.item()`) until stage 3a |
| DataLoader worker processes (stage 2a onwards) | separate `python.exe` processes without CUDA rows |

### Step 5: zoom and take the screenshots

Win + Shift + S, saved into the capture folder:
1. **`timeline_2steps.png`.** Drag across two `step` boxes in the main thread's *NVTX* row → right-click →
   **Zoom into Selection**. Show *GPU Metrics*, the default stream, and the main thread's *NVTX* and *CUDA API* in one picture.
2. **The stage view from [§6](#6-what-to-capture-for-each-stage).** Most BERT stages act inside one encoder layer:
   BERT-base has 12 identical layers. Zoom into one layer's run of kernels inside `fwd` to see a single attention block
   (stages 4a and 4b).
3. **`kernels_top10.png`.** Bottom pane: *Events View* drop-down → **Stats System View** → **CUDA GPU Kernel Summary**.

### Step 6: write it down

Replace `saw: TODO` in `notes.md` and tick the screenshot boxes.

## 5. Nsight Compute — one kernel in depth

About 1 minute per kernel. Profile the **top 3** kernels of a stage, one report each.

### Step 1: pick the kernels

```
tools\capture.bat -Model bert -Stage baseline -Tool ncu
```
This prints the top 5 kernels of the stage's latest nsys capture and the rule for stems. The rule is explained in
[GUIDE_resnet50.md §5](GUIDE_resnet50.md#step-1-pick-the-kernels). For BERT's GEMMs, keep enough of the name to tell
two GEMM variants apart.

| Name in nsys (real names from the BERT baseline) | Stem |
|---|---|
| `ampere_sgemm_64x64_nn` | `ampere_sgemm_64x64_nn` |
| `ampere_sgemm_128x64_tn` | `ampere_sgemm_128x64_tn` |
| `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x128_…>(…)` | `cutlass_80_simt_sgemm` |
| TF32 / BF16 stages: names containing `tf32` / `bf16` (e.g. `…bf16_s1688gemm…`) | that stem |
| compile stages: `triton_…_fused_…_<n>` | the name without `_<n>` |

### Step 2: capture

```
tools\capture.bat -Model bert -Stage baseline -Tool ncu -Kernels ampere_sgemm_64x64_nn,ampere_sgemm_128x64_tn,cutlass_80_simt_sgemm
```
Per kernel, the terminal shows `==PROF== Profiling "<kernel name>"` and `==PROF== Report: …\raw\ncu_<i>.ncu-repz`. At the end
comes the table: SM %, Memory %, Tensor (All) %, FMA %, achieved occupancy (also in `notes.md`). For the compile stages, add
`-WarmupS 60`. A warning "no report for '<stem>'" means nothing matched; ncu printed the names it saw just above.

<details><summary>Commands the script runs, per kernel</summary>

```powershell
ncu --profile-from-start off --kernel-name-base demangled -k "regex:<stem>" --launch-count 1 --set full `
    --target-processes all --force-overwrite -o <out>\raw\ncu_<i> `
    <base python.exe> tools/venv_exec.py -m tools.profile_run --config configs/bert/<stage>.toml --steps 3 --warmup-s 20
ncu --import <out>\raw\ncu_<i>.ncu-repz --page details --csv    # saved as <out>\ncu_details_<i>.csv
```
`--profile-from-start off` profiles the 3 steady-state steps on every thread. An NVTX range filter would skip the backward
GEMMs, which the autograd thread launches.
</details>

### Steps 3–7: open, read, screenshot, compare, write

Exactly as in [GUIDE_resnet50.md §5, Steps 3–7](GUIDE_resnet50.md#step-3-open-the-nsight-compute-report): open `raw\ncu_1.ncu-repz`, use
the **Details** page, and read these sections:
- **GPU Speed Of Light Throughput → GPU Throughput Chart**;
- the **Roofline** charts (*Single Precision* for FP32, *Tensor Core* for TF32/BF16);
- **Compute Workload Analysis → Pipe Utilization** (*FMA* vs *Tensor (All)*);
- **Memory Workload Analysis → Memory Chart**;
- **Occupancy**.

Save `sol_<i>.png`, `roofline_<i>.png` and `pipes_<i>.png`, and use **Add Baseline** for before/after.

FLOPs of a profiled launch from the command line: the `ncu --import … --page raw --metrics …` loop in
[GUIDE_resnet50.md §5 Step 4](GUIDE_resnet50.md#step-4-read-the-sections), with `bert` in the path (one launch, one
shape; the per-step FLOPs are the suite's `flops_per_step`).

Expected in the BERT baseline: the `sgemm` kernels are compute-bound (SM % above Memory %), with a high **FMA** bar and
**Tensor (All)** at 0 (FP32 on the CUDA cores). From stage 3b, Tensor (All) > 0.

**Caveats:**
- ncu locks the clocks and replays each kernel, so use percentages and roofline placement, never durations.
- ncu's roofline uses spec peaks. This laptop reaches FP32 8.95, TF32 22.3 and BF16 43.5 TFLOPS and 227 GB/s at its 50 W
  limit (`results/machine/<machine>/ceilings.json`).

## 6. What to capture for each stage

Each stage changes one thing (the header comment of its config file says what). Profile the stages in order and compare
each capture with the previous stage's. BERT has no stage 1: loading text is cheap, so the workers come with stage 2a.
Stages 3–4 use fixed pad-128 shapes; stages 5a and 5b are alternatives, both on top of 4c.

**Suite should show** is the *expected* effect on the timing: hold the measured `step x` (§2 step 2) against it, and say
in `notes.md` when they disagree.

| Stage | Suite should show (expected; check against `step x`) | Capture | Look at | Profile should show | Record in notes.md |
|---|---|---|---|---|---|
| `baseline` | the reference: ~79 seq/s (Step 1); drift check against it (RUNBOOK §3) | nsys, ncu ×3 | two-step zoom; CUDA API row; kernel summary | the GPU is busy almost all the time (`load` ≈ 1 % of the step); a `cudaStreamSynchronize` every step from `loss.item()`; FP32 SIMT GEMMs (`ampere_sgemm_*`, `cutlass_80_simt_sgemm_*`), tensor pipe 0 % | load share, GPU busy %, kernels/step, syncs/step, top-3 kernels + Time % |
| `stage2a_pretokenized` | about the same: loading was ~1 % of a step | nsys (optional) | main-thread `load` | `load` shrinks further (cached tokens + 2 workers); little else changes, and the suite numbers carry this stage | `step x`; load share |
| `stage3a_nosync` | a small gain: the GPU no longer waits for the CPU at every step end | nsys | CUDA API row; zoom out to all 20 steps | the per-step `cudaStreamSynchronize` is gone; the CPU launches ahead of the GPU | `step x`; syncs/step, GPU busy % |
| `stage3b_tf32` | faster: the GEMMs move to TF32 tensor cores | ncu ×3 (kernel names from its nsys run or the 3a one) | Compute Workload Analysis → Pipe Utilization | the GEMMs switch to TF32 tensor-core kernels; Tensor (All) > 0 | `step x`; tensor %, FMA %, AI + FLOP/s of the top GEMM |
| `stage3c_bf16` | the largest compute gain, but below 2×: softmax, LayerNorm, GELU and the casts don't speed up | nsys, ncu ×3 | kernel summary; GPU Metrics *Tensor Active* | BF16 GEMMs get much shorter; softmax, LayerNorm and GELU stay element-wise kernels, and autocast adds cast kernels. That part doesn't speed up | `step x`; time share: GEMMs vs element-wise + cast; tensor pipe % |
| `stage4a_sdpa` | faster: fused attention | nsys | kernel summary; one-layer zoom inside `fwd` and `bwd` | eager attention = batched matmul, softmax, dropout, batched matmul (several kernels per layer, forward and backward) → one fused attention kernel per layer forward, one or two backward | `step x`; attention kernels per step and their time, 3c vs 4a |
| `stage4b_compile` | faster steps; `first_step_s` much longer (the compile, excluded from the timed window) | nsys | kernel summary; one-layer zoom | `triton_` kernels fuse GELU, LayerNorm, dropout and residual adds; kernels/step drops; fewer launch gaps | `step x`; kernels/step (3c → 4a → 4b) |
| `stage4c_fused_opt` | a gain: `opt_ms_mean` down (one fused AdamW kernel instead of many launches) | nsys | GPU-projected `opt` range | AdamW's many launches collapse into a few fused kernels | `step x`; `opt` GPU time, kernels inside `opt` |
| `stage5a_dynamic_pad` | faster: far fewer padded tokens per batch (padding waste: `results/raw/<machine>/padding.csv`); `useful_tokens_per_s` up, `padded_token_frac` down (vs 4c) | nsys + recompiles ([§7](#7-counting-recompiles-stage-5a)) | zoom out to all 20 steps | step length varies with the longest sentence in each batch (up to 16 shapes); a recompile shows up as a long CPU-only stretch with an idle GPU | `step x`; shortest / longest step; recompiles |
| `final` (= `stage5b_buckets`) | faster too (vs 4c), with only 4 shapes and no recompiles; compare its `step x` with 5a's | nsys, ncu ×3, recompiles | zoom out to all 20 steps | only 4 step lengths (buckets 16 / 32 / 64 / 128), no recompiles. This is also the **"after" set**: the same screenshots as the baseline | `step x`; step lengths seen; ncu *Add Baseline* against the baseline |

`final.toml` has exactly the settings of `stage5b_buckets.toml`: the suite times it as `stage5b_buckets`; profile it
once, as `-Stage final` (its Before -> after uses the `stage5b_buckets` runs).

## 7. Counting recompiles (stage 5a)

`torch.compile` recompiles when it meets a new sequence length, until it switches to dynamic-shape kernels. The script
runs the same profiling target **without** a profiler, with PyTorch's recompile log on (`TORCH_LOGS=recompiles`):

```
tools\capture.bat -Model bert -Stage stage5a_dynamic_pad -Tool recompiles
tools\capture.bat -Model bert -Stage final -Tool recompiles
```
It takes ~1–2 min each. The training output is collected rather than shown. At the end it prints the number of
`Recompiling` lines and writes three files to `results\profiles\<machine>\<stage>\bert\recompiles\<stamp>\`: `recompiles.txt` (those
lines), `log.txt` (everything) and `notes.md`.

Expectation:
- 5a recompiles several times during warmup (one per new padded length, up to 16), then settles.
- `final` (4 buckets) stops within the warmup.

Check the end of `log.txt` for recompiles inside the profiled steps.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| cmd: *The system cannot find the file specified*; PowerShell: *The '<' operator is reserved for future use* | A `<stage>` placeholder was typed literally. Replace it with the stage name, e.g. `-Stage baseline`. |
| `ImportError: … pyarrow … An Application Control policy has blocked this file`, or `InductorError: ImportError: DLL load failed while importing cuda_utils` | Smart App Control blocks unsigned DLLs: pyarrow's (`arrow_acero.dll`, `parquet.dll`, so every BERT run fails) and the launcher Triton builds at run time (`cuda_utils….pyd` under `%USERPROFILE%\.cache\hpc-train-opt\triton\`, so every `torch.compile` stage fails, ResNet-50 too). Suites are affected as well. Check with `uv run python -c "import pyarrow.dataset"`, and in Event Viewer → Applications and Services Logs → Microsoft → Windows → CodeIntegrity → Operational (event 3077). **Only turning Smart App Control off fixes both** (Windows Security → App & browser control → Smart App Control settings). Read the dialog first: on many Windows 11 builds it can't be turned back on without resetting Windows. Rewriting `hpc/data/text.py` to avoid pyarrow would fix BERT only: Triton must build a fresh DLL, so no code change gets the compile stages (4b, 4c, final) past the block. This is your call. |
| `running scripts is disabled on this system` | You ran `tools\capture.ps1` directly. Use `tools\capture.bat`. |
| `ERROR: no config configs/bert/<x>.toml` | Typo in `-Stage`, or `-Model bert` missing (the default is resnet50). The message lists the valid names. |
| `hpc.env.PreflightError: Pre-flight failed: …`, then `ERROR: no report was written` | Plug in AC, set Power mode = Best performance, check with `uv run python -m hpc.env --preflight`. |
| `ERROR: no report was written` without a pre-flight error | The training itself failed (first suspect: the pyarrow block above). Run it without a profiler to see why: `uv run python -m tools.profile_run --config configs/bert/<stage>.toml --steps 3 --warmup-s 10`. |
| ncu prints `ERR_NVGPUCTRPERM` | GPU performance counters not enabled for all users: [§1](#1-once-per-machine). |
| `WARNING: no report for '<stem>'` | The stem matched nothing. Pick one from the list ncu printed. |
| Compile stages: long CPU-only stretches or a huge first step in the capture | Cold Inductor cache. Run the stage's suite first, or pass `-WarmupS 120` (nsys) / `-WarmupS 60` (ncu). For 5a, CPU-only stretches are also how recompiles look: [§7](#7-counting-recompiles-stage-5a). |
| `torch.compile` errors after a driver or PyTorch update | Delete `%USERPROFILE%\.cache\hpc-train-opt\` (Inductor + Triton caches) and rerun. |
| The profiled run is slower than the suite | Expected (profiler overhead). Never quote it. |

**Time budget:**

| Task | Time |
|---|---|
| nsys | ~2 min per stage, ≈ 25 min for all 10 (compile stages take longer) |
| ncu ×3 for baseline, 3b, 3c and final | ≈ 15 min |
| recompile counts | ≈ 5 min |
| **Total** | **≈ 45 min – 1 h** |

---

## Appendix: what replaced the old Python tools

Profiling used to be scripted in Python (`tools/profile.py`). Everything Nsight shows directly was removed from the Python
code. What stays: the launch target (`tools/profile_run.py`, `tools/venv_exec.py`), a thin wrapper that runs the Nsight
commands and reads Nsight's own CSV exports (`tools\capture.bat`), and the timing side (suites, per-phase timers, telemetry,
microbenchmarks, tables and figures). The full table is in [GUIDE_resnet50.md](GUIDE_resnet50.md#appendix-what-replaced-the-old-python-tools).
For BERT:
- py-spy isn't needed (the loader is ≈ 1 % of a step);
- cold-cache runs are ResNet-only;
- the recompile count is `tools\capture.bat -Tool recompiles`.
