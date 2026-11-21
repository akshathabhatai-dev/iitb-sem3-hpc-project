# ResNet-50 evaluation, stage by stage, as questions and answers

The questions asked while running the ResNet-50 evaluation, in the order they came up, with the answers and the
numbers measured. The procedure itself is [RUNBOOK.md](RUNBOOK.md) (timing) and [GUIDE_resnet50.md](GUIDE_resnet50.md)
(profiling); the theory behind each reading, with lecture-note citations (`P §19`, `L5 §8.2`, …), is
[PROFILING_CONCEPTS.md](PROFILING_CONCEPTS.md). Numbers are as measured on the dates given; re-query them with
`tools.query_results`.

Contents: [Stage 0: baseline](#stage-0-baseline-2026-11-10) · [Stage 1a: workers](#stage-1a-workers-2026-11-10) · [Stage 1b: prefetch](#stage-1b-prefetch-2026-11-10)

---

## Stage 0: baseline (2026-11-10)

### Planning: measuring what each change buys

**Q: How do we see the speedup each toml change gives?**
Time every stage several times, before and after its change, and compare the medians. One suite, `stages`, holds every
stage toml of both models, 5 repeats each. A stage's speedup is `step x` = its median samples/s ÷ the median of the
stage it inherits (`analysis.tables --stage`), flagged "within run-to-run noise" when |step x − 1| < 2 × the larger
cv. Speed never comes from a profiled run: the profiler slows the run. Decision record:
[plan/2026-11-10-stages-suite-speedup.md](plan/2026-11-10-stages-suite-speedup.md).

**Q: Do I comment out the other stages in the suite and uncomment them one by one?**
No: `--only <model>/<stage>` keeps just the matching configs, and runs already in `results/raw/rtx3000-ada-laptop_ultra9-185h/stages.csv` are skipped
(same `config_hash` and repeat), so re-running never repeats finished work.

### Timing the baseline

**Q: Should I run pre-flight first?**
Optional. `uv run python -m hpc.env --preflight` prints the verdict up front: on AC power, GPU power limit not capped
(battery / eco), Windows power mode equal to the recorded reference. Every timed run checks it again and refuses to
start if it fails. `--force` skips the check, but such data is never valid.

**Q: How do I time the baseline?**
`uv run python -m hpc.bench --suite stages --only resnet50/baseline`. 5 runs, each a fresh process: warm-up until the
GPU clock and temperature plateau, then a 60 s timed window (≥ 100 steps). It took ~17 min. Rows go to
`results/raw/rtx3000-ada-laptop_ultra9-185h/stages.csv`, one folder per run to `results/raw/rtx3000-ada-laptop_ultra9-185h/runs/`.

**Q: Where do I get how long the baseline took (mean, std)?**
```
uv run python -m tools.query_results --suite stages --config resnet50/baseline --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s
```
One row per run, then a summary across the 5 runs (mean, min, max, cv). std = cv × mean. Baseline: **step 810.9 ms,
cv 3.0 % (std ≈ 24 ms); 79.0 img/s mean, 79.7 median.**

**Q: What are `step_ms_mean`, `step_ms_p50`, `step_ms_p95`, `step_ms_cv`?**
Per run, over its ~100 timed steps, wall-clock time per step: mean, median, 95th percentile (the slow tail, e.g. loader
hiccups) and cv = std / mean within the run. Related columns: `gpu_step_ms_*` (GPU time per step), `data_wait_ms_*`
(time waiting for the next batch), `h2d_ms_mean`, `fwd_ms_mean`, `bwd_ms_mean`, `opt_ms_mean` (phases).

**Q: Does it agree with the earlier measurements?**
Yes. Step 1 measured the same config at ~80 img/s; the median is now 79.7, within 1 %. That is the drift check
(RUNBOOK §3): sessions are comparable, so stage-by-stage ratios are fair.

**Q: Why is one repeat slower than the others?**

| repeat | img/s | GPU ms/step | data wait ms | CPU % | GPU power limit W | verdict |
|---|---|---|---|---|---|---|
| 0 | 79.7 | 595 | 208 | 40 | 37.3 | lower power limit (Dynamic Boost): normal |
| 1 | 80.9 | 579 | 212 | 41 | 40.0 | normal |
| 2 | 77.9 | 604 | 218 | 39 | 35.1 | lower power limit: normal |
| 3 | 81.0 | 578 | 212 | 42 | 40.0 | normal |
| 4 | 75.6 | 565 | 281 | 52 | 40.1 | **disturbed**: GPU time normal, but more data wait and CPU use, so something else used the CPU |

A large spread is itself a finding (L5 §3.4: σ = interference). Repeat 4 can be re-timed: delete its row and re-run
the `--only` command, which runs just the missing repeat. (Pending decision.) All rows show `git_dirty = True` only
because of the untracked `docs/HPC-Capstone-Proposal - Copy.pdf`; moving it out keeps later rows clean.

### Nsight Systems

**Q: I ran `tools\capture.bat -Stage <stage> -Tool nsys` and got an error.**
`<stage>` is a placeholder: type the stage's name, `tools\capture.bat -Stage baseline -Tool nsys`.

**Q: There are several capture folders. Which one is real?**
`results\profiles\baseline\resnet50\nsys\20261110-1126`: it has `notes.md` and the CSV exports. `20261110-1018` and
`20261025-1041` hold only `raw\`: captures that stopped early. Delete them.

**Q: I'm new to Nsight Systems. How do I read the window?**
The time axis runs along the top (the 20 profiled steps take ~16.6 s; the first view shows ~4). Every row is one track
over time, grouped in a tree: *CPU (22)* = total CPU load; *GPU → GPU Metrics* = sampled hardware counters (how busy
the GPU's units are); *Processes → python.exe → CUDA HW* = what the GPU actually ran (kernels, copies); *Threads* =
what each CPU thread did, with the code's NVTX boxes (`step` › `load`, `h2d`, `fwd`, `bwd`, `opt`). The bottom pane
(*Stats System View*) has whole-capture tables. Hover a box for its duration; drag across the ruler to measure a span;
right-click → *Zoom into Selection*. The one idea: the CPU prepares and queues work, the GPU executes it; the bottleneck
is whichever side the other waits on, so look at what the CPU does while the GPU is idle. (PROFILING_CONCEPTS §4.)

**Q: So what is the bottleneck? (four passes)**
1. *Is the GPU busy all the time?* *GPU Active* / *SMs Active*: ~0.62 s working, ~0.2 s white, once per step. A
   GPU-bound run is one unbroken bar. The GPU idles about a quarter of each step.
2. *What fills the gaps?* *CPU (22)* is busy exactly in them. The main thread's *NVTX* row shows `load` (205–228 ms)
   right above each gap: JPEG decoding in the training process (`num_workers = 0`). Its *CUDA API* row shows ~575 ms of
   `cudaStreamSynchronize` (`loss.item()`): the CPU waits for the GPU and cannot start the next batch. Nothing overlaps.
3. *Rule out the rest.* Copies: *PCIe RX* spikes once per step, 38.5 MB in ~7 ms; *CUDA HW* is 98.9 % kernels, 1.1 %
   memory. Launch overhead: kernels sit back to back inside each GPU block (676 per step, ~0.9 ms each vs ~15 µs to
   launch one).
4. *Inside the GPU block:* see the kernel-table question below.

**The bottleneck is loading data on the CPU, serialised with GPU compute: input-bound** (L5 Table 7: "GPU idle, CPU
busy"). Almost exactly the data-loader demo of L5 §8.2.

**Q: How much can fixing it give?**
From the suite (not the profile): step 810.9 ms = data wait 226 ms + GPU 584 ms. Overlapped, a step can't be shorter
than max(226, 584) = 584 ms, so at most **810.9 / 584 = 1.39×** (~110 img/s) for the data stages. A measured gain
clearly above that would mean something else changed (L5 §8.2 overlap bound; P §1.2 Amdahl).

**Q: What does the GPU spend its 584 ms on? How do I read the kernel table?**
Columns: *Time* = share of all GPU kernel time (sorted); *Total Time* and *Instances* are over the 20 steps (÷ 20 for
per step); *Avg / Med / Min / Max* per call. Names: `wgrad` = convolution backward (weights), `dgrad` = convolution
backward (input), `scudnn_…` = FP32 convolution (`s` = single precision), `bn_bw` = BatchNorm backward,
`elementwise…CUDAFunctor_add` = adds (residuals, gradient sums), `elementwise…BinaryFunctor` = most likely ReLU backward
(49 per step, one per ReLU). Grouped: **convolutions ≈ 57 %, BatchNorm ≈ 20 %, elementwise ≈ 20 %, optimizer ~1 %.**
*Tensor Active* is flat 0: the convolutions run on the ordinary FP32 units, not the tensor cores. That is the GPU's own
bottleneck, for later: 3b (TF32) and 3c (BF16) for the convolutions; 3c, 4a (channels last), 4b (compile / fusion) for
the memory-bound BatchNorm and elementwise kernels; 4c for the optimizer, which at ~1 % of the step is the "chai"
(P §1.2) until everything else has shrunk. The GPU-side `step` boxes show `fwd` ~170 ms and ~620 ms in total: backward
≈ 2× forward, as expected (W1 §5.3).

**Q: What looks odd but isn't a problem?**
- The Min/Max spread in the kernel table (`add` 2 µs to 3.9 ms): one kernel name covers every layer size.
- *GPC Clock* dips while the GPU works and recovers in the gaps: the laptop's power cap. That's why the suite waits
  for a plateau and why profiled ms (623) differ from suite ms (584).
- "Busy is not working" (P §13): the main thread stays *running* through `cudaStreamSynchronize` (CUDA spin-waits),
  and the `libiomp5md` threads (PyTorch's CPU thread pool) run ~200 ms past each `load` before sleeping.
- Rows to ignore: Windows *Idle* / *DPC Delegate*, `torch_cpu` (the autograd thread; *Alert by thread id* = asleep),
  *Stream 29*, flat *Memory Usage*, *PCIe Read/Write Requests*, *Profiler overhead*.

**Q: What do I record?**
Into the capture folder: `timeline_2steps.png` (drag across two `step` boxes on the main thread's NVTX row →
right-click → *Zoom into Selection*), `load_gap.png` (zoom into one `load`), `kernels_top10.png` (bottom pane, first 10
rows). Then the `saw:` line in `notes.md`, in your own words, e.g. *"The GPU and the loader take turns: each step the GPU
idles ~220 ms while the main thread decodes JPEGs, then the CPU blocks ~575 ms in cudaStreamSynchronize while the GPU
computes. Tensor Active is 0 (FP32 on CUDA cores). Hiding the load can give at most 811/584 = 1.39×."* (GUIDE §4 steps
5–6.)

### Nsight Compute

**Q: The issue is loading. Do we need Nsight Compute, or go straight to stage 1a?**
Not for this decision. Nsight Compute zooms into one GPU kernel, and the bottleneck isn't a kernel: even infinitely
fast kernels would not remove the ~220 ms wait (P §18: Nsight Compute only after Nsight Systems names a kernel). The
baseline's Nsight Compute reports are still part of the record, as the "before" for 3b / 3c and the final comparison
(GUIDE §6), and they already exist: `results\profiles\baseline\resnet50\ncu\20261025-1054` (4 kernels). Only the GUI
screenshots and `saw:` are missing; do them any time before stage 3b. What they already say (P §21–22):

| kernel | SM % | Memory % | Tensor % | reading |
|---|---|---|---|---|
| `CUDAFunctor_add` | 4.7 | 91.6 | 0 | memory-bound, already near peak bandwidth: only fusion (4b) or fewer bytes (3c) help |
| `wgrad_alg0_engine` | 52.3 | 65.9 | 0 | FP32 on CUDA cores: tensor cores (3b, 3c) are the lever |
| `dgrad_engine` | 68.8 | 77.8 | 0 | same |

### py-spy

**Q: Which tool fits this bottleneck, then?**
A CPU sampling profiler, because the bottleneck is on the CPU (P §3, §26): py-spy shows what inside `load` takes the
time. `tools\capture.bat -Stage baseline -Tool pyspy` (GUIDE §8): it starts a training, waits 45 s, samples the process
100 times a second for 30 s, and writes `flamegraph.svg` and `notes.md`.

**Q: I ran it (`pyspy\20261110-1618`, 2,999 samples). What does it show?**

| where the main thread is | share of samples | stage that attacks it |
|---|---|---|
| `loss.item()` (`hpc\train.py:113`): waiting for the GPU | 66.2 % | 3a (no per-step sync) |
| loading (`next_batch` → `__getitem__`) | 28.1 % | 1a moves all of it into worker processes |
| ↳ file open + JPEG decode + RGB convert | 47 % of loading | 2b (smaller, pre-resized JPEGs) |
| ↳ crop + resize | 23 % of loading | 2b |
| ↳ normalise | 12 % of loading | 2a (normalise on the GPU) |
| ↳ to-float (`to_dtype`) | 4 % of loading | 2a (ship uint8) |
| ↳ other transforms + collate | 14 % of loading | — |
| forward launch / h2d copy | 1.8 % / 1.4 % | — |

Readings:
- Loading is 28.1 % of the samples, the same 28 % the suite measured as data wait: a sampling profiler and CUDA-event
  timing agree.
- Decode + resize are 70 % of the loading time. That is why 2b (pre-resized 256-px JPEGs in shards) matters most once
  the GPU gets faster and the loader has to keep up.
- The 66 % in `loss.item()` is the `cudaStreamSynchronize` from the timeline. py-spy counts it as busy because CUDA
  spin-waits: busy is not working.
- No backward or optimizer frames: the backward kernels are launched by PyTorch's C++ autograd thread, and py-spy sees
  Python frames only. Time spent in C code (PIL's JPEG decoder) is shown under the Python line that called it
  (`load (PIL\ImageFile.py:425)` is the decode).
- To check in the browser: open `flamegraph.svg`, Ctrl+F `decode` or `resize`, hover a box for its sample count.

### Before stage 1a

**Q: What is left before stage 1a?**
1. Baseline evidence: the 3 Nsight Systems screenshots + `saw:`, the py-spy `saw:`, the RAMMap screenshot (below);
   Nsight Compute screenshots any time before 3b.
2. Decide on repeat 4 (below).
3. The worker calibration (below), *before* timing 1a.
4. Stage 1a: `uv run python -m hpc.bench --suite stages --only resnet50/stage1a_workers` →
   `uv run python -m analysis.tables --stage resnet50/stage1a_workers` (expect at most ~1.39×) →
   `tools\capture.bat -Stage stage1a_workers -Tool nsys`.

**Q: After py-spy, what do I run next?**
The RAMMap screenshot first (5 min, needs a warm cache), then the worker calibration (~30 min, unattended).

**Q: How do I take the RAMMap screenshot? (GUIDE §7a, ~5 min, by hand)**
It shows that "warm" means the dataset sits in RAM (the Windows file cache), so warm-run "disk" reads are RAM reads.
1. Warm the cache: `uv run python -m tools.warm_cache`.
2. Start `D:\Software\RAMMap\RAMMap.exe` **as administrator** (right-click → *Run as administrator*).
3. *File Summary* tab → click the **Standby** column header to sort by it: the Food-101 files (`…\data\food-101\…`) are
   at the top, with their MB in Standby.
4. Screenshot → `results\profiles\baseline\resnet50\rammap\<yyyyMMdd-HHmm>\standby.png` (create the folder).
5. Optional: *Empty → Empty Standby List*, then F5: the files are gone, which is what a cold run starts from. This leaves
   the cache cold, so warm it again before the calibration (its command below starts with `warm_cache`).

**Q: How do I run the worker calibration? (RUNBOOK §2.1, ~30 min, unattended)**
In cmd, all four in one go:
```
uv run python -m tools.warm_cache && uv run python -m tools.mb_loader --config configs/resnet50/baseline.toml && uv run python -m tools.mb_loader --config configs/resnet50/stage2a_uint8_gpu.toml --skip-stall && uv run python -m tools.mb_loader --config configs/resnet50/stage2b_shards.toml --skip-stall
```
- **What it does:** for 0, 1, 2, 4, 6, 8, 10, 12, 16 and 20 workers, it measures how many images per second the CPU side
  can deliver with no GPU work (20 s warm-up, 30 s counted). That is the loader's *supply* curve (`results/raw/rtx3000-ada-laptop_ultra9-185h/loader_supply.csv`,
  plus `loader_epoch_stall.csv` for the baseline: the first-batch stall at an epoch boundary with and without
  persistent workers). The 2a and 2b curves are kept for later stages, when a faster GPU needs more images per second.
- **Why first:** `stage1a_workers.toml` had a provisional `num_workers = 8`. Every later stage inherits it, so changing it
  after 1a is timed changes every later stage's config hash and re-runs them all.
- **Why `warm_cache` first:** `mb_loader` does not warm the file cache itself, and the suite runs with the dataset in RAM.
- **Keep the machine idle** while it runs (no Nsight GUI, no browser): the sweep is CPU-bound, so any other load lowers
  the curve. Write `saw:` lines and take screenshots before or after, not during.
- **Afterwards:** pick the worker count (next question) and set it in `configs/resnet50/stage1a_workers.toml` with the
  reason.

**Q: The calibration is done. How do I interpret the results? (2026-11-10)**
Read them with `uv run python -m tools.query_results --suite loader_supply --cols num_workers images_per_s
cpu_core_ms_per_image system_cpu_pct` and `--suite loader_epoch_stall`. The baseline curve (JPEG files, float), read as
a scaling study (L4 §9, L5 §10.3):

| workers | img/s | speedup vs 1 | efficiency | gain per added worker | CPU ms per image | machine CPU % |
|---|---|---|---|---|---|---|
| 0 | 294 | — | — | — | **53.7** | **75** |
| 1 | 272 | 1.00 | 100 % | — | 3.7 | 6 |
| 2 | 561 | 2.06 | 103 % | 289 | 3.6 | 11 |
| 4 | 988 | 3.63 | 91 % | 214 | 4.1 | 22 |
| 6 | 1326 | 4.88 | 81 % | 169 | 4.6 | 33 |
| **8** | **1546** | **5.68** | **71 %** | **110** | **5.3** | **42** |
| 10 | 1547 | 5.69 | 57 % | 0 (outlier) | 6.6 | 68 |
| 12 | 1885 | 6.93 | 58 % | 85 (vs 8) | 6.4 | 62 |
| 16 | 2203 | 8.10 | 51 % | 80 | 7.3 | 81 |
| 20 | 2345 | 8.62 | 43 % | 36 | 7.9 | 91 |

What it says:
1. **0 workers = the baseline's loader, and it burns the CPU.** 294 img/s is 218 ms per batch of 64, the same as the
   training's 226 ms data wait. But it costs 53.7 ms of CPU per image against 3.7 ms with one worker: 15× the CPU for
   the same work, 75 % of the whole machine. That is PyTorch's thread pool spinning inside the training process, the
   `libiomp5md` spin seen in Nsight Systems ("busy is not working", P §13). Worker processes run PyTorch with one
   thread each, so they don't spin.
2. **1 worker is slightly slower than 0** (272 vs 294): each batch is handed over from the worker process to the
   training process (L3 §5: workers are processes), and the thread pool no longer helps. It uses 15× less CPU.
3. **The curve bends after 6–8 workers.** The CPU has 6 P-cores + 8 E-cores + 2 LP E-cores (22 threads). Beyond ~6–8,
   workers land on slower E-cores and hyperthread siblings, and all cores share one power budget, so each image costs
   more CPU (3.6 → 7.9 ms) and each extra worker adds less (289 → 36 img/s). Karp–Flatt (L4 §12.1) gives an effective
   serial fraction of 3.4 % at 4 workers, 5.8 % at 8, 7.0 % at 20: growing with the worker count, so the loss is
   contention, not a fixed serial part.
4. **There is no plateau** up to 20 workers (still +6 % from 16 to 20), so RUNBOOK's first rule ("smallest count within
   ~5 % of the plateau") would pick 20: wrong. The 10-worker point is an outlier (more CPU than 12 workers for the
   throughput of 8; one 30 s sample per point), not the knee.
5. **What actually decides it: supply against GPU demand** (L5 §8.2 overlap bound). Once the loader delivers more than
   the GPU consumes, the GPU is the critical path and more workers buy nothing:

| pipeline (stages it feeds) | GPU demand | 4 workers | 6 workers | 8 workers |
|---|---|---|---|---|
| JPEG files, float (1a, 1b) | ~110 img/s (FP32) | 988 (9×) | 1326 (12×) | 1546 (14×) |
| JPEG files, uint8 (2a) | ~110 img/s | 1619 (15×) | 2088 (19×) | 2446 (22×) |
| shards (2b to 4c) | up to ~450 img/s (estimate for the end of the ladder) | 2797 (6×) | 4085 (9×) | 4859 (11×) |

6. **The later stages' data changes show up already.** CPU per image with one worker: files 3.7 ms → uint8 2.2 ms (−40 %)
   → shards 1.2 ms (−68 %). py-spy predicted the shards' gain: decode + resize were 70 % of loading. The uint8 gain is
   larger than py-spy's 16 % for normalise + to-float, probably because uint8 batches are also 4× smaller to collate
   and hand over between processes.
7. **Epoch stall (8 workers):** without persistent workers the first batch of *every* epoch takes 22–27 s (Windows
   spawns 8 new Python processes, each importing torch); with them, 22 s once, then 0.33 s. Keep
   `persistent_workers = true`. The timed window doesn't see this, but a training run would: 27 s is ~4 % of a
   Food-101 epoch at 110 img/s and ~16 % at 450 img/s.

**Decision: keep `num_workers = 8`** (only the comment in `stage1a_workers.toml` changed, so no config hash changed):
supply ≥ 10× the GPU demand on every pipeline; the end of the efficient part of the curve (71 %); the epoch-stall
measurement was made at 8 workers, so it describes stage 1a directly; and workers wait when the prefetch queue is full,
so in training they only use the CPU the GPU's demand requires. 4 or 6 would also work; 8 keeps more margin for cold-cache
runs. RUNBOOK §2.1 now states this supply-vs-demand rule.

**Prediction for stage 1a** (the hypothesis to check): data wait drops to near 0 (supply 1546 ≫ demand ~110), so the
step falls toward the GPU's ~584 ms plus the still-synchronous float copy: about 109 img/s, at most ~1.39×. In Nsight
Systems: the GPU gaps vanish; `cudaStreamSynchronize` is still there (removed in 3a).

**Q: Should I re-time repeat 4?**
Your call. It costs ~4 min; a normal run gives 80–81 img/s, which would move the baseline median from 79.7 to about
80.5 (every later stage's `step x` divides by it). To do it, delete that run's row
from `results/raw/rtx3000-ada-laptop_ultra9-185h/stages.csv` (and its folder `results/raw/rtx3000-ada-laptop_ultra9-185h/runs/baseline-r4-20261110-110907/`), then run
`uv run python -m hpc.bench --suite stages --only resnet50/baseline`: only the missing repeat runs. Do it before or after
the calibration, not during.

---

## Stage 1a: workers (2026-11-10)

`num_workers = 8`, `persistent_workers = true` (chosen by the loader sweep above).

### Timing

**Q: I timed it (`uv run python -m hpc.bench --suite stages --only resnet50/stage1a_workers`). What did it buy?**
```
uv run python -m analysis.tables --stage resnet50/stage1a_workers
```
**113.3 img/s against the baseline's 79.7: step x 1.42 (+42 %), "measurable"** (run-to-run cv 1.0 %, baseline 2.9 %).
Step time 810.9 → 567.1 ms.

**Q: The prediction was at most 1.39×. Why did it beat its own ceiling?**
The ceiling assumed the GPU time stays the same, and it didn't. Means over the 5 runs
(`uv run python -m tools.query_results --suite stages --config resnet50/baseline resnet50/stage1a --cols gpu_step_ms_mean
data_wait_ms_mean h2d_ms_mean fwd_ms_mean bwd_ms_mean opt_ms_mean sm_clock_median power_mean_w power_limit_mean_w
cpu_pct_mean`):

| | baseline | stage 1a | change |
|---|---|---|---|
| step | 810.9 ms | 567.1 ms | −30 % |
| data wait | 226 ms | 0.6 ms | gone |
| GPU time per step | 584 ms | 566 ms | −3 % |
| forward / backward | 173 / 395 ms | 169 / 366 ms | −2 % / −7 % |
| H2D copy | 6.9 ms | 15.9 ms | +9 ms (still small) |
| SM clock (median) | 1560 MHz | 1776 MHz | +14 % |
| GPU power, mean / limit | 31 / 38.5 W | 46 / 48.4 W | limit +26 % |
| CPU (whole machine) | 43 % | 8.8 % | −80 % |

On this laptop the CPU and GPU share one power budget, and the GPU's power limit rises when the CPU is idle (the limit
moves within 35–50 W; `results/machine/rtx3000-ada-laptop_ultra9-185h/reference.json`). In the baseline, PyTorch's thread pool spun through every
`load` and used up to 75 % of the CPU, so the GPU got 35–40 W. In stage 1a the workers do the same decoding with one
thread each, the CPU drops to 9 %, the GPU gets ~48 W, its clock rises 14 % and the kernels run faster.

The 1.42× splits into two factors: hiding the load, 811 → 584 ms = 1.39× (exactly the predicted ceiling), times a
faster GPU, 584 → 566 ms = 1.03×. 1.39 × 1.03 = 1.43 ≈ the measured 810.9 / 567.1. A CPU-side change sped up the GPU
kernels: optimisations interact (P §9.2), here in our favour, and only measuring shows it.

**Q: Why did the H2D copy get slower?**
The batch now arrives from a worker process through shared memory, and the copy from that pageable (unpinned) memory
is slower than from the training process's own memory. At 16 ms (2.8 % of the step) it is the next target: stage 1b
pins the memory and copies on a side stream, overlapped with compute.

**Q: Anything else in the numbers?**
- The noise lived in the loader, as the baseline timeline suggested: within a run, step cv is now 0.3–1 %
  (`step_ms_p95` 568 vs `step_ms_p50` 565); across runs, 1.0 %.
- Repeat 0 is 2 % slower (577 ms): its GPU power limit was 45.4 W against ~49 W for the others (the first run of the
  session). CPU use was normal, so it is valid.
- The baseline's repeat 4, if re-timed, would move this step x from 1.42 to about 1.41.

### Nsight Systems

**Q: I captured it (`nsys\20261110-1746`). How do I read it and find the next bottleneck?**
The same four passes as the baseline, with the capture's `Before -> after` table for the numbers.
1. *Is the GPU busy all the time?* Almost: *GPU Active* is one continuous bar with a thin slit at each step boundary.
   GPU busy 72.6 → 95.2 %, idle gaps ≥ 100 ms 19 → 0, load share 25.9 → 0.1 % (1 ms). The *CPU (22)* row is nearly flat:
   the thread-pool spin is gone, which is what gave the GPU its extra power.
2. *What's left outside the kernels?* ~5 % of the step. The H2D copy (the green tick on the CUDA HW *Memory* row): 38.5
   MB in 15.5 ms ≈ 2.5 GB/s, a quarter of the link's measured 10–12 GB/s (`results/machine/rtx3000-ada-laptop_ultra9-185h/ceilings.json`), because it
   copies from unpinned shared memory on the default stream, so the kernels wait for it. And a slit after each sync:
   the main thread's *CUDA API* row is now almost all `cudaStreamSynchronize`, the CPU waiting ~95 % of the step, so
   **the CPU is no longer the bottleneck**. The slit is wider under the profiler; in the suite, step (567 ms) and GPU
   time (566 ms) differ by < 1 ms.
3. *Launch overhead?* 676 launches × ~12 µs ≈ 8 ms of CPU per step, and the CPU runs far ahead (work waits up to 542 ms
   in the GPU queue). No.
4. *Inside the GPU:* the kernels are now the bottleneck (kernel-bound, P §19).

| group | share of GPU time | kernels | limited by |
|---|---|---|---|
| convolutions | 52 % (296 ms) | `wgrad`, `dgrad`, `scudnn_…` | compute, FP32 on CUDA cores (*Tensor Active* 0) |
| elementwise | ~22 % | `CUDAFunctor_add` 9.0 %, `threshold_kernel_impl` 7.7 % (ReLU backward, confirmed by the full name), `launch_clamp_scalar` 4.8 % (ReLU forward; 49 per step) | memory (ncu: `add` at 92 % of memory SOL) |
| BatchNorm | 21 % (118 ms) | `bn_bw_…`, `bn_fw_…` | memory |
| GEMMs, optimizer | ~4 % | cuBLAS, optimizer | — |

**Q: Why did some kernels speed up a lot and others hardly at all?**
The roofline, measured (P §22, L5 §5). The GPU clock rose 14 % but memory bandwidth didn't change. The same kernels,
baseline capture → stage 1a capture: compute-heavy convolutions 8–24 % faster (`dgrad` ×0.76, `wgrad` ×0.83,
`scudnn_128x128` ×0.85); memory-bound kernels only 3–4 % (`add` ×0.97, ReLU backward ×0.97, BatchNorm ×0.96). A
compute-bound kernel's time follows the clock; a memory-bound kernel's follows bandwidth.

**Q: So what is the next bottleneck?**
GPU compute itself. Ranked by share (P §1.2): **FP32 convolutions, 52 %**: tensor cores (3b TF32, 3c BF16) are the big
lever; **memory-bound BatchNorm + ReLU + add, ~43 %**: fewer bytes (3c), layout (4a channels last), fusion (4b compile).
The "chai" is the 16 ms copy plus the sync slit, ~3 % of the step, and that is what the next ladder stages target:

| next stages | target | expected |
|---|---|---|
| 1b pinned memory + side stream | hide the 16 ms copy behind compute | ≤ ~1.03× |
| 2a uint8 | 4× fewer bytes to copy; normalise on the GPU | small |
| 2b shards | cold-cache reads; supply margin for a faster GPU later | warm ≈ same |
| 3a no per-step sync | the slit after `loss.item()` | within noise |
| 3b / 3c | tensor cores | large |

Small or "within noise" results for 1b–3a are valid findings that this profile predicts; the proposal's stage order
puts the data stages first.

**Q: What do I record?**
`timeline_2steps.png` (the two-step zoom, which is also the §6 stage view for 1a) and `kernels_top10.png` into the
capture folder, and a `saw:` line, e.g. *"The GPU gaps are gone (busy 73 → 95 %) and the CPU now waits in
cudaStreamSynchronize ~95 % of each step: the GPU is the bottleneck. Convolutions (52 %, FP32, Tensor Active 0) and
memory-bound BN/ReLU/add (~43 %) remain; the 16 ms pageable H2D copy is the next small target (1b)."*

### Next

**Q: Timing done. What next?**
1. Profile it: `tools\capture.bat -Stage stage1a_workers -Tool nsys`. Its `notes.md` opens with **Before -> after**:
   this step x, plus a profile table against the baseline capture (`20261110-1126`).
2. In the GUI (GUIDE §6, row `stage1a_workers`): the two-step zoom. Expect `load` to shrink to a short wait for a batch
   the workers already decoded, the GPU gaps to vanish (one continuous bar), `cudaStreamSynchronize` still there (it
   goes in 3a), and the GPU clock steady instead of dipping and recovering. Record step x, load share, GPU busy %.
3. Optional: `tools\capture.bat -Stage stage1a_workers -Tool pyspy` (GUIDE §8): the decode and resize work now sits
   under `_worker_loop` in the worker processes.
4. No Nsight Compute for 1a (GUIDE §6 lists only nsys): the kernels are the same ones, just faster.
5. Then stage 1b: `uv run python -m hpc.bench --suite stages --only resnet50/stage1b_prefetch`. Its ceiling: hiding the
   ~16 ms copy behind compute, 567 → ~551 ms, at most ~1.03×. With a 1 % cv that is still measurable (noise threshold
   2 %), but "within noise" would be plausible too (GUIDE §6).

---

## Stage 1b: prefetch (2026-11-10)

`pin_memory = true`, `prefetch_factor = 4`, `prefetcher = "stream"`: pinned host memory, and a side CUDA stream that
copies batch i+1 while batch i computes.

### Timing

> **Superseded (2026-11-14).** The timing and readings in this section measured a prefetcher whose copy never
> overlapped compute (see [The step-boundary gap](#the-step-boundary-gap-2026-11-14)).
> Those 5 rows moved to `results/raw/rtx3000-ada-laptop_ultra9-185h/stages_1b_waitstream.csv`; 1b is re-timed after the fix.

**Q: I timed it (`uv run python -m hpc.bench --suite stages --only resnet50/stage1b_prefetch`). What did it buy?**
`uv run python -m analysis.tables --stage resnet50/stage1b_prefetch`: **116.7 img/s against 1a's 113.3: step x 1.03
(+3.0 %), measurable** (noise threshold 2 × 1.0 % = 2.0 %); **1.46× vs the baseline**. Step 567.1 → 549.6 ms. Exactly
the predicted ceiling (≤ ~1.03×, hiding the ~16 ms copy). *(Later found: the gain was pinned memory making the copy
faster, 15.5 → 6.0 ms, not overlap.)*

**Q: Is the gain where it should be?**

| | stage 1a | stage 1b |
|---|---|---|
| H2D on the training stream | 15.9 ms | 0.003 ms (the copy now runs on the side stream, overlapped) |
| forward / backward / optimizer | 168.9 / 365.9 / 8.3 ms | 168.8 / 365.2 / 8.3 ms |
| GPU time per step | 566.4 ms | 543.0 ms (= fwd + bwd + opt) |
| SM clock / GPU power limit | 1776 MHz / 48.4 W | 1779 MHz / 49.2 W |
| CPU (whole machine) | 8.8 % | 13.6 % |

Yes. Unlike 1a, nothing else moved: same kernel times, same clock, same power limit. The whole gain is the copy leaving
the critical path (P §20: copies on their own stream overlap compute; L3 §14.2: pinned memory is what makes the copy
asynchronous). The extra CPU is PyTorch's pin-memory thread copying each batch into pinned memory, plus deeper
prefetching; it did not lower the GPU's power limit.

**Q: What is left outside the kernels now?**
Step 549.6 − GPU 543.0 = 6.6 ms per step (1.2 %): the slit between steps, after `loss.item()` and before the next
step's first kernel. That is stage 3a's target: at most 549.6 / 543.0 = 1.012×, so expect "within noise" there.
*(Wrong attribution, found 2026-11-14: ~6 ms of it was the serialised copy, ~1 ms the slit. After the fix 3a's
ceiling is ~1.002×.)* *(Measured 2026-11-16: 3a gave 1.10×. The sync part did match ~1.002× (about 0.9 ms per step); the
rest is 3a's other change, `cudnn.benchmark`, which swapped the backward convolution algorithms. This bound covered only
the slit, not the kernels.)*

### Next

**Q: Timing done. What next?**
1. Profile it: `tools\capture.bat -Stage stage1b_prefetch -Tool nsys` (its `Before -> after` compares with the 1a
   capture `20261110-1746`).
2. In the GUI (GUIDE §6, row `stage1b_prefetch`): on *CUDA HW*, the H2D copy now sits on a second stream and runs
   *while* the current step's kernels run (overlap). In *GPU Metrics*, compare copy activity with *SMs Active*: expand
   *GPU Active* (▸) for *Async Copy Engine Active*, or use *PCIe RX*. In `notes.md`, syncs per step should drop from 3
   to 1 (only `loss.item()` is left; the pageable copies were the other two). Save the overlap zoom (the §6 stage view),
   `timeline_2steps.png`, `kernels_top10.png`, and write `saw:`.
3. No Nsight Compute: the kernels are unchanged.
4. Then stage 2a: `uv run python -m hpc.bench --suite stages --only resnet50/stage2a_uint8_gpu`. Prediction: throughput
   within noise, because the copy is already hidden and the GPU normalisation kernel is tiny. The evidence is elsewhere:
   H2D 38.5 → 9.6 MB per step, and CPU per image down ~40 % (loader sweep: 3.7 → 2.2 ms at one worker). It matters
   later, when a faster GPU needs a faster loader.

### The step-boundary gap (2026-11-14)

**Q: In Nsight I still see a gap between steps with `prefetcher = "stream"`. Is that right?**
No. In capture `nsys/20261110-1832` *GR Active* / *SMs Active* have a ~6 ms slit at every step boundary, and the 38.5 MB
*Memcpy HtoD* (Stream 13, pinned, 6.1 ms) sits exactly inside it; its launch latency is 61 µs, so it was issued when
the GPU was already idle. Two more readings agree:
- `nsys_nvtx_gpu_proj_sum.csv`: both copies belong to `load` (2 GPU ops, 6.0 ms projected vs 0.75 ms of CPU): they are
  issued after the previous step's `loss.item()` returned.
- Suite: step − GPU = 6.6 ms in 1b against 0.7 ms in 1a.

**Q: Why, if the copy has its own stream?**
Two causes, each enough to serialise it (found with torch.profiler timelines of real steps: CUPTI timestamps, share of
the copy that ran while a kernel ran):
1. **Prefetcher order** (`hpc/data/vision.py`): `__next__` queued batch i+1's copy, then `wait()` called
   `wait_stream(side)`, which waits for *everything* queued on the side stream, including that copy. With
   `loss.item()` every step the CPU cannot run ahead, so every step ran [copy i+1] then [compute i]. Fix: the NVIDIA
   Apex order, wait first, then queue the next copy.
2. **The suite's own timer** (`hpc/timing.py`): `StepTimer` records CUDA timing events at the start of every step.
   When the compute stream's last operation was `loss.item()`'s 4-byte device-to-host copy, an event recorded after
   the next upload is queued waits behind that upload, and the kernels behind the event wait too. Without the timer
   the fixed prefetcher overlapped 91 %; with it, 0 %. Fix: `begin_step` launches a one-element kernel before its first
   event (~10 µs per step). The nsys path (`tools/profile_run.py`) never used `StepTimer`, so captures only had cause 1.

| real ResNet-50 steps | copy hidden behind kernels | GPU gap at the step boundary |
|---|---|---|
| no copy (batch already on the GPU) | — | ~1.1 ms |
| old prefetcher order | 0 % | ~7.5 ms |
| copy on the compute stream (control) | 0 % | ~7.4 ms |
| fixed order, no timer | 92–95 % | ~1.4 ms |
| fixed order + `StepTimer` (before the timer fix) | 0 % | ~7.7 ms |
| both fixes, real DataLoader + `StepTimer` | 91 % | ~1.2 ms |

Dev run through `hpc.train` (`--force`, not data): step − GPU 6.5 → 1.1 ms; at full clock 543 ms per step, 117.8 img/s.

**Q: So what did the first 1b timing measure?**
Pinned memory alone: the copy got 2.6× faster (15.5 → 6.0 ms) and the two pageable-copy syncs per step went away, but
the copy stayed on the critical path. That is the +3 %. The speedup matched the predicted ceiling, which hid the
problem: check the mechanism in the profile, not only the number (PROFILING_CONCEPTS §5). The 5 rows are kept in
`results/raw/rtx3000-ada-laptop_ultra9-185h/stages_1b_waitstream.csv` (`uv run python -m tools.query_results --suite stages_1b_waitstream --summary`);
capture `20261110-1832` is the before-fix evidence (note at the top of its `notes.md`).

**Q: Should I run the bench now?**
Yes, after the fix is committed. Machine idle, Nsight closed, on AC (pre-flight must pass):
1. `uv run python -m hpc.bench --suite stages --only resnet50/stage1b_prefetch` (~20 min; `--dry-run` lists 5 to go).
2. `uv run python -m analysis.tables --stage resnet50/stage1b_prefetch`. Expect step ≈ GPU 543 + ~1 ms, ~117.5 img/s,
   step x vs 1a ≈ 1.04; `step_ms_p50` − `gpu_step_ms_p50` ≈ 1 ms and `gpu_span_frac` ≈ 0.998
   (`uv run python -m tools.query_results --suite stages --config resnet50/stage1b --cols step_ms_p50 gpu_step_ms_p50 gpu_span_frac`).
3. `tools\capture.bat -Stage stage1b_prefetch -Tool nsys`: at a step boundary the Stream 13 copy sits under the step's
   first kernels and *SMs Active* has no slit; in `notes.md` GPU busy rises (98.2 % before) and GPU utilisation can
   exceed 100 % (it adds copy time to kernel time, so > 100 % only when they overlap). Save the overlap zoom,
   `timeline_2steps.png`, `kernels_top10.png`; write `saw:`.
4. Baseline and 1a stay valid: their copies are on the compute stream by design (nothing to serialise), and the timer's
   extra kernel is ~10 µs in a 570–810 ms step.

### Re-timed and re-captured (2026-11-14)

**Q: In the new capture (`nsys/20261114-1332`) the gap is < 1 ms. Is that OK?**
Yes. Zoomed to a step boundary, the 38.5 MB *Memcpy HtoD* (Stream 13, 3.08 ms) sits on its own row under
*[All Streams]* while the next step's forward kernels run on the row below: the copy is hidden. What is left (~0.94 ms
in the screenshot) is not the copy but the `loss.item()` round trip: the GPU finishes the step, the CPU wakes from
`cudaStreamSynchronize`, takes the next batch, queues its copy and launches the first forward kernel, and the GPU idles
meanwhile. It matches the ~1.1 ms measured with the batch already on the GPU (table above). 0.94 / 565 ms = 0.2 % of
the step: stage 3a (`sync_every_step = false`) removes it, so 3a's ceiling is ~1.002× ("within noise" expected). Also
in the capture: GPU busy 98.2 → 99.1 %, the copy now runs at 11.7 GiB/s (the link's 10–12 GB/s), syncs per step 1.

**Q: `notes.md` says GPU utilisation 100.2 %. How?**
nsys's `gpu_time_util` adds copy time to kernel time; it is not the share of time the GPU did something. Above 100 %
is only possible when copies overlap kernels, so here it is evidence of the overlap. It also means utilisation − busy
is just the copy time, overlapped or not, not the "copy running alone" time an earlier answer here claimed (corrected
above). Overlap shows as GPU busy rising, utilisation > 100 %, and the copy and kernels at the same time on the
timeline.

**Q: The suite says cv 51.9 % and "within run-to-run noise". Why?**
`uv run python -m tools.query_results --suite stages --config resnet50/stage1b --cols samples_per_s step_ms_p50
step_ms_mean step_ms_p95 window_s steps`:

| repeat | img/s | step p50 | step mean | step p95 | window |
|---|---|---|---|---|---|
| 0, 2, 3 | 117.8 / 118.0 / 117.8 | 543 ms | 543 ms | 545 ms | 60 s |
| 1 | 41.9 | 543.8 ms | 1538 ms | 573 ms | 153 s, 100 steps |
| 4 | 32.1 | 543.9 ms | 2007 ms | 588 ms | 199 s, 100 steps |

Repeats 1 and 4 are disturbed: almost every step is normal (p50, p95), but one or a few steps hold ~100 s and ~146 s of
stall inside the window, with `gpu_span_frac` ≈ 1, so the GPU work itself was held up (the machine sleeping or locking,
or another program using the GPU). Not data about 1b (L5 §3.4: σ = interference). The three clean runs are exactly the
prediction: 543 ms per step (GPU 542 + ~1 ms), ~118 img/s, step x ≈ 118 / 113.3 = 1.04, with cv ~0.1 %.

**Q: What do I do with repeats 1 and 4?**
Re-time them: delete their two rows from `results/raw/rtx3000-ada-laptop_ultra9-185h/stages.csv` and their folders
`results/raw/rtx3000-ada-laptop_ultra9-185h/runs/stage1b_prefetch-r1-20261114-131503/` and `stage1b_prefetch-r4-20261114-132359/`, then, machine idle (no Nsight GUI,
no sleep/lock), run `uv run python -m hpc.bench --suite stages --only resnet50/stage1b_prefetch`: only the two missing
repeats run (~8 min). Then `uv run python -m analysis.tables --stage resnet50/stage1b_prefetch`, and re-capture
`tools\capture.bat -Stage stage1b_prefetch -Tool nsys` so `notes.md`'s Before -> after quotes the clean step x.

**Q: Where in Nsight Systems do I find "GPU busy 99.1 %"?**
Nowhere as one number: `tools/capture.ps1` (`Get-NsysSummary`) computes it from two of the CSVs that `nsys stats`
exports into the capture folder: GPU busy = sum of *Total Time* over all kernels (`nsys_cuda_gpu_kern_sum.csv`, the
GUI's *Stats System View → CUDA GPU Kernel Summary*) ÷ the length of the `profiled` NVTX range (`nsys_nvtx_sum.csv`;
in the GUI, hover `profiled [11.318 s]` on the NVTX row). 1b before the fix: 11.100 / 11.299 s = 98.2 % (10.0 ms
per step without a kernel); after: 11.223 / 11.319 s = 99.1 % (4.8 ms per step: the ~0.9 ms boundary slit plus
small launch gaps between the 676 kernels and the memsets). Not the same as the *99.0 % Kernels / 1.0 % Memory* labels
on the CUDA HW row: those split the GPU's *operation* time between kernels and copies, not wall time. GPU utilisation
is `nsys analyze`'s `gpu_time_util` rule (`analyze_gpu_time_util_threshold=101.csv`), which adds copy time to kernel
time.

### Where is the bottleneck now? (2026-11-14)

**Q: In the new capture, how do I find the bottleneck? Is it on the GPU side now?**
Yes. The same four passes:
1. *GPU busy all the time?* *GPU Active* / *SMs Active* is one solid bar, with only a hairline at each step boundary:
   GPU busy 99.1 %.
2. *Anything outside the kernels?* The 38.5 MB copy (*Events View*: Memcpy HtoD, Stream 13, 3.08 ms, source **Pinned**,
   11.66 GiB/s ≈ the link's measured 12.5 GB/s) runs under the next step's first kernels: hidden. The tiny Memcpy HtoD
   next to it (3.4 µs) is the labels; the Memcpy DtoH on Stream 7 (2.7 µs) is `loss.item()`; the Memsets (~3 µs each)
   are negligible. Left: the ~0.9 ms `loss.item()` round trip per step (3a, ceiling ~1.002×).
3. *Is the CPU keeping up?* *CPU (22)* is nearly flat, and the main thread's *CUDA API* row is almost all
   `cudaStreamSynchronize`: the CPU waits for the GPU. 676 launches × ~13 µs ≈ 9 ms of CPU per ~565 ms step.
4. *So the kernels are the bottleneck:* convolutions 55 % of GPU time (310 ms per profiled step; FP32, *Tensor Active*
   empty), BatchNorm 21 %, elementwise ~22 % (`add` 8.7 %, ReLU backward 7.6 %, ReLU forward), GEMMs 3 %, optimizer
   1.4 %.

**Q: The GPU is 99 % busy. Does that mean it is used well?**
No: busy is residency, not productivity (L5 §6.3, L4 §6.1). The suite's clean 1b runs achieve **2.86 TFLOPS, 32 % of
the measured FP32 peak** (8.95 TFLOPS, `results/machine/ceilings.json`; `--cols achieved_tflops pct_of_measured_peak`),
and only 13 % of the TF32 peak (22.3) and 7 % of the BF16 peak (43.5). The time is full; the arithmetic units are not.

**Q: How do I get those TFLOPS in Nsight Systems?**
You can't: Nsight Systems measures time and activity (*SM Issue*, *Tensor Active*), not arithmetic done. The number is
the suite's: achieved = FLOPs per step × steps ÷ window = 1.554 × 10¹² × 111 / 60.29 s = 2.86 TFLOPS. FLOPs per step
come from PyTorch's `FlopCounterMode` on the first batch (`hpc/train.py` `count_flops`: one forward + backward;
convolutions and matrix multiplies only, BatchNorm / ReLU / add count ~0). Peaks were measured once with large matrix
multiplies (`tools/mb_roofline.py` → `results/machine/ceilings.json`). Query:
`uv run python -m tools.query_results --suite stages --config resnet50/stage1b --cols achieved_tflops pct_of_measured_peak flops_per_step steps window_s`.

By hand with Nsight: FLOPs per step from the model (ResNet-50 forward ≈ 4.1 G multiply-adds = 8.2 GFLOPs per image;
training ≈ 3× forward (W1 §5) ≈ 24.6 GFLOPs × 64 ≈ 1.57 TFLOP, within 1 % of the counter), divided by the step time
(hover a `step` box, or *Stats System View → NVTX Range Summary*, row `step`, *Avg* ≈ 566 ms): ≈ 2.75 TFLOPS, lower
than the suite because the profiled run is slower. Dividing by the conv + GEMM kernel time instead (310 + 18 ms per
step, `notes.md`) gives ≈ 4.7 TFLOPS ≈ 53 % of FP32 peak *while those kernels run*, matching ncu's 52–73 % SM
throughput; the step average drops to 32 % because 43 % of the time is BatchNorm / ReLU / add, which move bytes but do
almost no arithmetic. Per-kernel achieved FLOP/s comes from Nsight Compute's *Roofline* section (hardware counters).

**Q: How do I get the kernel table (top kernels) from the command line?**
It is already exported: `<capture>\nsys_cuda_gpu_kern_sum.csv` (sort by *Time (%)*). To print it, the command in the
GUI's *CLI command* box: `"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.6.1\target-windows-x64\nsys.exe"
stats -r cuda_gpu_kern_sum <capture>\raw\nsys.sqlite` (add `--format csv` for CSV). Just the top-kernel list:
`tools\capture.bat -Stage <stage> -Tool ncu` without `-Kernels`. In `nsys\20261114-1600` the top 3 by GPU time are
`CUDAFunctor_add` 9.0 % (1.005 s over 20 steps), `wgrad_alg0_engine` 8.1 % (0.90 s), ReLU backward
(`threshold_kernel_impl`) 7.8 % (0.87 s).

**Q: Can I run Nsight Compute on the top 3 and get the FLOPs from it?**
Yes for per-kernel FLOPs, FLOP/s and arithmetic intensity (the roofline position); no for the per-step total.
`tools\capture.bat -Stage stage1b_prefetch -Tool ncu -Kernels CUDAFunctor_add,wgrad_alg0_engine,threshold_kernel_impl`
(~1 min per kernel; append `,ampere_scudnn` for a forward convolution). `add` and `wgrad` should match the baseline
report (same kernels, locked clock): a consistency check; ReLU backward is new. Then the FLOP counters, from the
command line (GUIDE §5 step 4): FP32 FLOPs = 2 × FFMA + FADD + FMUL, FLOP/s = FLOPs ÷ duration, intensity = FLOPs ÷
DRAM bytes. Limits:
- One launch per kernel (`--launch-count 1`) = one layer's shape. `wgrad` runs 15 times per step on different layers
  (1.8–4.5 ms), so its FLOPs × 300 is not the total; the per-step 1.554 TFLOP stays the suite's (`FlopCounterMode`,
  confirmed by the hand count ~1.57).
- `add` does 1 FLOP per element and ReLU backward ~0 (compare + select): both are memory traffic; the FLOPs live in
  the convolutions.
- ncu runs at a locked base clock, so its FLOP/s are below training speed: compare shares and positions, not speeds.
- From 3b on, tensor-core work is not in the FP32 counters: read the *(Tensor Core)* roofline chart.

### Nsight Compute on the top 3 (2026-11-14)

**Q: I ran it (`ncu\20261114-1645`). What does it say?**

| # | kernel (share of GPU time, nsys) | SM % | Memory % | FMA % | Tensor % | achieved occupancy | baseline report |
|---|---|---|---|---|---|---|---|
| 1 | `CUDAFunctor_add` (9.0 %) | 4.7 | 91.4 | 0.8 | 0 | 81 % | 4.7 / 91.6 |
| 2 | `wgrad_alg0_engine<128, 6, 8, …>` (4.7 %) | 52.6 | 66.3 | 42.0 | 0 | 33 % | 52.3 / 65.9 |
| 3 | ReLU backward, `threshold_kernel_impl` (7.8 %) | 5.8 | 95.7 | 0.7 | 0 | 80 % | — |

- **Same as the baseline** (`add` and `wgrad` within 0.4 pp): the kernels did not change from baseline to 1b, so all of
  1a's and 1b's speed-up happened outside the kernels (overlap, clock), as nsys said. *Add Baseline* (GUIDE §5 step 6)
  shows this as ~0 deltas.
- **Which `wgrad`:** the stem matches four template instances and ncu took the first launched, `<128, 6, 8, …>` (4.7 %),
  not the largest, `<128, 5, 5, …>` (8.1 %). Read it as "a `wgrad` kernel"; the four together are 18.8 % of GPU time.

**Q: What do I check in the GUI, and what do I conclude?**
Open `raw\ncu_<i>.ncu-repz`, page **Details**, one section at a time:

| section | `add` and ReLU backward | `wgrad` |
|---|---|---|
| **GPU Speed Of Light Throughput** (bars; also *DRAM Throughput*) | Memory 91–96 %, Compute ~5 %: memory-bound, *at* the roof. The kernel already runs as fast as memory allows | Compute 53 %, Memory 66 %: neither near 100 %, so partly latency-bound (P §21.1) |
| **Roofline (Single Precision)**, hover the dot | `add` far left (~1 FLOP per 12 bytes ≈ 0.08) on the slanted bandwidth roof; ReLU backward does ~0 FP32 FLOPs (compare + select), so its dot may be missing | far right (high FLOP/byte), well below the FP32 compute roof |
| **Memory Workload Analysis → Memory Chart** | DRAM traffic ≈ 2 reads + 1 write per element, low L2 hit rate: streaming, no reuse. Only not reading the data again (fusion) or smaller data (BF16) helps | shared memory and L1 carry the reuse; DRAM traffic modest |
| **Compute Workload Analysis → Pipe Utilization** | FMA < 1 %, Tensor 0: no arithmetic to speed up | FMA 42 %, **Tensor 0**: FP32 on CUDA cores |
| **Occupancy** | ~80 %: not the problem (P §21.2) | 33 % achieved: read the *limiter* (registers or shared memory per block). cuDNN's kernel, not ours to change (P §19.2) |
| **Warp State Statistics** (`wgrad`) | — | the top stall reason: *Long Scoreboard* = waiting on memory, *MIO / Short Scoreboard* = shared memory, *Math Pipe Throttle* = arithmetic |
| ncu's rule messages (the hints under each section) | read them as hypotheses; for these kernels "memory is heavily utilised" is the whole story | read the occupancy / stall hints the same way |

Conclusions (P §22 "how to act on a roofline position"):
- **Elementwise kernels (`add` 9.0 %, ReLU backward 7.8 %, ReLU forward 4.8 %), likely BatchNorm (21 %) too:** on the
  slanted roof, so nothing inside them can be tuned. They get faster only with fewer bytes (3c BF16: ~2×) or fewer
  passes over memory (4b compile fuses ReLU / add / BatchNorm chains; 4a channels-last changes the layout BN and conv
  work on).
- **Convolutions (`wgrad` family 18.8 %, all convs 55 %):** FP32 on the CUDA cores, tensor pipe idle, partly
  latency-bound. The lever is a tensor-core kernel, which cuDNN picks once TF32 (3b) or BF16 (3c) is allowed; the
  memory at 66 % caps a TF32-only gain at roughly 1.5× for this kernel (rough guide above).

**Q: These are the roofline charts of the 3 kernels. How do I read them?**
The chart (*GPU Speed Of Light Throughput → Overview Rooflines*): log axes; y in TFLOP/s ("1 = 1e+12"). The upper flat
line is the FP32 roof (~14 TFLOP/s: spec, at ncu's locked 1.53 GHz), the lower one FP64 (1/64 of it; nothing here uses
FP64); the slanted line is DRAM bandwidth (~250 GB/s); the squares are the ridge points (FP32 ≈ 56 FLOP/byte). The dot is
the kernel, from hardware counters. P §22: left of the ridge = memory-bound; on a roof = at the limit.

| kernel (launch profiled) | dot | reading | lever |
|---|---|---|---|
| `add`, 2.63 ms, grid 50 176 × 128 | I ≈ 0.17 FLOP/B, ~0.04 TFLOP/s (0.3 % of the FP32 roof), **on the slanted roof**; DRAM 91 % | at the bandwidth limit: "already optimal, only an algorithmic change helps, move right, not up" (P §22) | fewer bytes per element (3c BF16 moves the dot right along the roof: ~2×) or fewer passes (4b fusion) |
| ReLU backward, 268 µs, grid 6 272 × 128 | **no dot** | 0 FP32 FLOPs (compare + select): nothing to plot, pure data movement; DRAM 96 % | same: fewer bytes, fusion |
| `wgrad`, 2.46 ms, 118 registers/thread | I ≈ 160 FLOP/B, ~5.5–6 TFLOP/s (~40 % of the FP32 roof): **right of the ridge, well below the flat roof** | not DRAM-limited (DRAM 13 %); "compute-bound but underperforming" (P §22). Busiest unit: L2 at 66 % (ncu's hint), occupancy 33 % | tensor cores raise the flat roof (3b, 3c); the L2 at 66 % caps a TF32-only gain at ~1.5× |

Cross-checks that make the dots believable:
- `add`: grid 50 176 × 128 threads × 8 elements = 51.4 M = 64 × 256 × 56 × 56, the residual tensor of ResNet's first
  stage. 12 bytes per element = 617 MB in 2.63 ms = 234 GB/s ≈ DRAM 91 %; `a + alpha·b` is one FMA = 2 FLOPs per
  element: 103 MFLOP / 2.63 ms = 0.039 TFLOP/s, I = 2 / 12 = 0.17. Exactly the dot.
- ReLU backward: 6 272 × 128 × 8 = 6.4 M = 64 × 2048 × 7 × 7, the last stage's output: the first ReLU backward to run.
- `wgrad`: a 3 × 3 convolution in any ResNet-50 stage is ~14.8 GFLOP for a batch of 64 (2 · 64 · H·W · C_out · C_in · 9
  is the same in every stage); 14.8 GFLOP / 2.46 ms = 6.0 TFLOP/s, matching the dot, so this is likely one.
- `wgrad`'s 33 % occupancy is register-limited (P §21.2): 65 536 registers ÷ 118 per thread = 555 threads → 2 blocks of
  256 = 512 of the 1536 an Ada SM can hold = 33 %, the achieved value. cuDNN's kernel, not ours to tune.

Two more views: for `wgrad`, switch the drop-down from *Overview Rooflines* to *Hierarchical Roofline (Single
Precision)*: it adds L1 and L2 dots, and the L2 dot sits much closer to its roof, the limit the DRAM view hides. And in
*Occupancy*, *Block Limit Registers* = 2 confirms the arithmetic above. Save the three charts as `roofline_1..3.png`.

**Q: How does this lead to stages 2a and 2b?**
It doesn't: 2a and 2b change the CPU side, the copy and storage, which Nsight Compute never sees. Their evidence is
elsewhere: py-spy (decode + resize 70 % of loading → 2b; normalise + to-float 16 % → 2a), the loader sweep (CPU per
image at one worker 3.7 → 2.2 ms with uint8 → 1.2 ms with shards), nsys (38.5 MB copied per step). What ncu *does* give
is a prediction of their GPU side:
- **2a** adds one cast + normalise kernel on the GPU. It's elementwise, so memory-bound like rows 1 and 3 (its dot:
  one FMA, 2 FLOPs per 1 byte read + 4 written ≈ 0.4 FLOP/byte, on the slanted roof next to `add`): cost ≈
  bytes ÷ bandwidth = (9.6 MB uint8 read + 38.5 MB float32 written) ÷ ~210 GB/s ≈ 0.23 ms per step (0.04 % of 543 ms).
  The copy shrinks 3.1 → ~0.8 ms but was already hidden. **Expect warm-cache throughput within noise.** One thing to
  check, learned in 1a: less CPU work can raise the GPU's power limit (`power_limit_mean_w`, `sm_clock_median`).
- **2b** sends the GPU the same 64 × 3 × 224 × 224 batch, so the kernels are identical: no GPU change. **Warm: within
  noise; cold cache: the real test** (GUIDE §7b cold runs).
- When 3b/3c raise the GPU's demand to ~250–450 img/s, the loader still keeps up warm at 8 workers (files 1546, uint8
  2446, shards 4859 img/s), so on this machine 2a/2b show in CPU use and cold runs, not warm throughput.

What ncu motivates is the GPU half of the ladder: 3b / 3c for the convolutions, 3c / 4a / 4b for the memory-bound 43 %.

**Q: What next?**
1. Screenshots `sol_<i>.png`, `roofline_<i>.png`, `pipes_<i>.png` and `saw:` in `ncu\20261114-1645\notes.md`, e.g.
   *"Kernels unchanged since the baseline. add and ReLU backward sit at the memory roof (91–96 %), so only fewer bytes
   (3c) or fusion (4b) can speed them up; wgrad runs FP32 on CUDA cores (FMA 42 %, tensor 0, occupancy 33 %): the
   tensor-core stages 3b/3c are its lever."*
2. Re-time 1b's repeats 1 and 4 (above).
3. Stage 2a: `uv run python -m hpc.bench --suite stages --only resnet50/stage2a_uint8_gpu`.

**Q: Now that nsys points at kernels, do we need to run Nsight Compute?**
Not a new capture for 1b. P §18's rule (ncu once nsys names kernels) now applies, but the kernels are the same ones the
baseline ran: same names, FP32, NCHW, 676 per step. The data stages changed what feeds the GPU, not what it runs, and
ncu locks the clocks, so the 1a clock gain and 1b's hidden copy would not move its percentages. The baseline reports
(`results\profiles\baseline\resnet50\ncu\20261025-1054`) are this stage's Nsight Compute answer, and now is the time to
read them (GUIDE §5 steps 3–7: open `raw\ncu_1..4.ncu-repz`, screenshots `sol_<i>.png`, `roofline_<i>.png`,
`pipes_<i>.png`, a `saw:` line):

| kernel | SM % | Memory % | Tensor % | reading (P §21–22) | rough ceiling if its arithmetic were free (1 / Memory %) |
|---|---|---|---|---|---|
| `CUDAFunctor_add` | 4.7 | 91.6 | 0 | memory-bound at the bandwidth roof: only fewer bytes (3c) or fusion (4b) help | 1.09× |
| `dgrad_engine` (conv backward, input) | 68.8 | 77.8 | 0 | FP32 FMA on CUDA cores, memory close behind | 1.29× |
| `wgrad_alg0_engine` (conv backward, weights) | 52.3 | 65.9 | 0 | neither near 100 %: partly latency-bound (occupancy 33 %) | 1.52× |
| `ampere_scudnn_128x64` (conv forward) | 73.0 | 55.3 | 0 | the most compute-heavy | 1.81× |

What this predicts for 3b (TF32 tensor cores, operands stay FP32 in memory, so roughly the same bytes): the conv
kernels can get ~1.3–1.8× faster, not the 2.5× that the TF32 / FP32 peak ratio (22.3 / 8.9) suggests, because memory
becomes their limit. With convolutions at 55 % of the step (Amdahl, P §1.2): 1 / (0.45 + 0.55 / 1.3) ≈ 1.14× to
1 / (0.45 + 0.55 / 1.8) ≈ 1.32×. A rough range (TF32 kernels are different algorithms with different traffic); the
suite measures it. 3c (BF16) halves the bytes as well, which lifts both the conv bound and the memory-bound 43 %.
New ncu captures come when the kernels change: 3b (ncu ×3), 3c, 4a/4b and final (GUIDE §6).

**Q: Anything odd in this capture?**
- The *GPC Clock Frequency* tooltip read 1,300 MHz at one point; the clean suite runs median ~1,790 MHz. That tooltip is
  one moment's sample, and the clock moves with the power cap under the profiler: steps on the NVTX row range
  565–595 ms and `fwd` 154–176 ms between neighbouring steps, while the suite's per-step spread is ~0.1 %. More reason to
  take speeds only from the suite.
- The raw report was renamed to `stage1b-f.nsys.nsys-rep` to tell the tabs apart. That's fine: the summary and
  `-Tool compare` read the CSV exports, not the report.

**Q: What next?**
1. Re-time repeats 1 and 4 (above: delete their rows and run folders, then
   `uv run python -m hpc.bench --suite stages --only resnet50/stage1b_prefetch`, ~8 min, machine idle), then
   `uv run python -m analysis.tables --stage resnet50/stage1b_prefetch`. Expect step x ≈ 1.04 vs 1a, "measurable".
   `notes.md` of `nsys\20261114-1332` still quotes the disturbed step x (cv 51.9 %): `tools\capture.bat -Stage
   stage1b_prefetch -Tool compare` prints the updated Before -> after (no profiler, nothing written); paste its
   *Speedup* lines over the old ones. No new capture needed.
2. The 1b screenshots (`timeline_2steps.png`, the overlap zoom, `kernels_top10.png`) and `saw:` for `nsys\20261114-1332`.
3. The baseline ncu screenshots and `saw:` (the table above).
4. Stage 2a: `uv run python -m hpc.bench --suite stages --only resnet50/stage2a_uint8_gpu`. Expect "within noise":
   the copy it shrinks (38.5 → 9.6 MB) is already hidden, and it adds a small cast + normalise kernel on the GPU
   (~0.2 ms, memory-bound). Its value is CPU per image (−40 % in the loader sweep), which matters once 3b/3c make the GPU
   faster. 2b and 3a are expected "within noise" too; the big step is 3b.

## Stage 2a: uint8_gpu (2026-11-14)

**Q: What does `stage2a_uint8_gpu.toml` improve, and how?**
It changes one key, `data.transfer = "uint8_gpu"`, on top of 1b. That changes two things, and both are on the data side:
1. *CPU work per image.* `make_transform` (`hpc/data/vision.py`) now stops after `PILToTensor`, so the workers no longer
   run `ToDtype(float32)` and `Normalize` (16 % of loading in py-spy). The workers also collate a tensor 4× smaller and
   pass it between processes. Loader sweep: 3.7 → 2.2 ms per image with one worker (−40 %), and 1546 → 2446 img/s
   with 8 workers.
2. *Bytes over PCIe.* The batch crosses as uint8: 64 × 3 × 224 × 224 = 9.6 MB instead of 38.5 MB. At the measured
   ~12 GB/s, the pinned copy should take ~0.8 ms instead of 3.1 ms.

On the GPU, `ToDevice` computes `x.float().sub_(255·mean).div_(255·std)`. That equals `(x/255 − mean)/std`, with the
/255 folded into the constants. In course terms: PCIe is ~50× narrower than device memory, so send the compact form
and expand it on the GPU (L3 §14).

*A correction to the ncu estimate above (one fused kernel, 0.23 ms):* eager PyTorch launches three elementwise kernels
(the cast, `sub_` and `div_`). Together they move ~202 MB, about 1 ms per step at ~210 GB/s, which is 0.2 % of 543 ms.
They run on the prefetch side stream inside `StreamPrefetcher._preload`, so they overlap compute (but share its SMs).
Two things stay the same: decode, crop and resize still run on the CPU (2b's target), and the model's kernels are
identical.

Prediction: warm throughput within noise, because 1b's data wait is 0.1 % and its copy is already hidden. Look instead
at `cpu_pct_mean` (11.1 % in 1b's clean runs) and, after what 1a taught us, `power_limit_mean_w` and
`sm_clock_median`. In nsys, expect a Memcpy HtoD of 9.6 MB (~0.8 ms), followed by three short kernels on the same
stream.

**Q: 1b showed the GPU ~100 % busy. Shouldn't we be optimising kernels instead?**
Yes. The kernels are now the bottleneck, and 2a, 2b and 3a are each predicted to be within noise for warm throughput.
But "100 % busy" measures time, not work: 1b reaches 2.86 TFLOPS, which is 32 % of the FP32 peak and 13 % of the TF32
peak, and *Tensor Active* stays empty (see "Where is the bottleneck now?"). The kernel stages don't hand-write kernels.
They make cuDNN and PyTorch choose or generate better ones:

| stage | kernel change | target (1b GPU time) |
|---|---|---|
| 3b tf32 | convolutions on tensor cores | convs 55 % |
| 3c bf16 | tensor cores, and half the bytes | convs + memory-bound ~43 % |
| 4a channels_last | NHWC, the layout tensor-core convs want | convs, BatchNorm |
| 4b compile | fuses BatchNorm / ReLU / add chains | elementwise ~22 % |
| 4c fused_opt | one optimizer kernel | optimizer 1.4 % |

2a and 2b stay because they are in the proposal's order and every later stage inherits them (3b → 3a → 2b → 2a). A
within-noise result is still a finding, and they give the loader spare capacity for when 3b/3c raise GPU demand from
~110 to ~250–450 img/s (2b also helps with a cold cache). Timing one takes ~8 min.

**Q: So 2a sends fewer bytes, and that raises the kernels' arithmetic intensity?**
No. Arithmetic intensity is a property of a kernel: FLOPs per byte moved between GPU memory and the SMs (P §21, L5).
2a changes no model kernel. The first conv still reads the same 38.5 MB float32 batch from GPU memory and does the same
FLOPs, so every dot on the roofline stays where it was. The bytes 2a removes travel over a different link, PCIe from
host to device. 2a also adds three kernels with very low intensity: the cast does 0 FLOP/B, and `sub_` and `div_` each
do about 0.125 FLOP/B. Kernel intensity goes up in 3c (BF16: the same FLOPs on half the bytes) and in 4b (fusion: no
trip to DRAM between fused ops). 3b raises the compute roof, not the intensity.
You can draw the PCIe link as a roof of its own. Per step, 1.554 × 10¹² FLOPs ÷ 38.5 MB ≈ 40,000 FLOP per PCIe byte
(160,000 after 2a). The PCIe ridge is 8.95 TFLOPS ÷ 12.5 GB/s ≈ 720 FLOP/B. Even before 2a the step sat ~56× to the
right of that ridge, so PCIe was never the limit. That is the "within noise" prediction from another angle.

**Q: 1b is done. What do I run for 2a, and then 2b? (2026-11-15)**
First, 1b's stages rows still hold the two disturbed repeats (r1 41.9, r4 32.1 img/s; run IDs
`stage1b_prefetch-r1-20261114-131503`, `-r4-20261114-132359`), so 1b's cv is 52 %. `analysis.tables` calls a step
"within noise" when |step x − 1| < 2 × the larger cv. 2a's parent is 1b, so with 1b at cv 52 % *any* 2a result would be
flagged as noise. Re-time those two first (see "What do I do with repeats 1 and 4?" above). Then, for each stage, on an
idle machine on AC with no Nsight GUI open:

| step | 2a | 2b |
|---|---|---|
| time it (5 runs, ~10 min) | `uv run python -m hpc.bench --suite stages --only resnet50/stage2a_uint8_gpu` | `… --only resnet50/stage2b_shards` |
| what did it buy | `uv run python -m analysis.tables --stage resnet50/stage2a_uint8_gpu` | `… --stage resnet50/stage2b_shards` |
| where the gain shows (CPU side) | `uv run python -m tools.query_results --suite stages --config resnet50/stage1b resnet50/stage2 --cols cpu_core_s_per_sample cpu_pct_mean samples_per_s h2d_ms_mean power_limit_mean_w sm_clock_median` | same command (it lists 1b, 2a and 2b together) |
| profile | `tools\capture.bat -Stage stage2a_uint8_gpu -Tool nsys`: Memcpy HtoD 9.6 MB (~0.8 ms) instead of 38.5 MB, plus three short kernels (cast, `sub_`, `div_`) on the prefetch stream | GPU unchanged, so nsys is optional. The test is a cold cache, in an **elevated** window: `tools\capture.bat -Stage stage2a_uint8_gpu -Tool cold`, then `tools\capture.bat -Stage stage2b_shards -Tool cold`, then `uv run python -m analysis.tables --suite step2_cold` (~15 min each, run each once) |
| optional | `tools\capture.bat -Stage stage2a_uint8_gpu -Tool pyspy`: the normalise and to-float frames (30 % + 4 % of worker samples in 1b) are gone | `-Stage stage2b_shards -Tool pyspy`: worth running, because it is where 2b's change shows (see "Can py-spy show anything for 2b?" below) |

No ncu capture for either stage: the model kernels are unchanged, and ncu comes back at 3b (GUIDE §6).

## Stage 2b: shards (2026-11-14, before timing)

**Q: What does `stage2b_shards.toml` improve, and how?**
It sets two keys on top of 2a: `root = "food-101-256"` and `source = "shards"`. Both change storage and decoding on the
CPU side. The GPU receives the same uint8 batch of 64 × 3 × 224 × 224, so the copy and the kernels don't change.
1. *Less to decode (do the work once).* `tools/build_shards.py` resized every image once, to a short side of 256 px
   (JPEG quality 90). Train shrinks from 3.58 to 1.67 GiB, about 50 → 23 KB per image, and a 4:3 image has ~2.7× fewer
   pixels. Decoding plus crop/resize was 70 % of loading in py-spy, and that work scales with pixel count. The one-off
   build took 686 s for train with 16 workers (`build_shards.csv`).
2. *A few large sequential reads instead of 75,750 small ones* (the I/O wall, W1 §6.3, L5 §7.3). There are 76 tar shards
   of ~22 MiB each, and each worker streams whole shards (`wds.split_by_worker`). Before, every ~50 KB file needed its
   own open, read and close, and each open also paid for NTFS metadata and a Defender scan.
Loader sweep: CPU per image with one worker drops from 2.2 to 1.2 ms (−45 %), and 8 workers go from 2446 to 4859 img/s.
What it costs:
- Shuffling uses shard order plus a 1000-sample buffer instead of a full permutation. Train was shuffled once at build
  time, so every shard mixes classes.
- Small RandomResizedCrops now upsample from 256 px instead of from the originals (up to 512 px), which changes
  augmentation slightly. `converge.csv` is the check.
Prediction, warm cache: within noise, because supply (4859 img/s) is far above demand (~113 img/s). Watch
`cpu_pct_mean`, `power_limit_mean_w` and `sm_clock_median`.
Prediction, cold cache (an estimate, not measured): in the cold baseline (`step1_cold`, 0 workers), cold reads added
1/69.3 − 1/79 s ≈ 1.8 ms per image on the main thread. Spread over 8 workers, the per-file loader (2a) would still
supply about 8 ÷ (3.3 + 1.8 ms) ≈ 1,600 img/s cold, ~14× demand. So on this laptop 2b probably stays within noise even
with a cold cache. GUIDE §6's "cold cache: much faster" compares against the 0-worker baseline, which mixes the gains
of 1a, 1b, 2a and 2b. To measure 2b's own cold effect, time 2a cold as well. Every non-baseline stage writes to
`step2_cold`, and there `analysis.tables` gives 2b's step x against 2a.
Commands:
- warm: `uv run python -m hpc.bench --suite stages --only resnet50/stage2b_shards`
- cold (elevated window, ~15 min each; the 2a run is optional, not in GUIDE §7b):
  `tools\capture.bat -Stage stage2a_uint8_gpu -Tool cold`, then `tools\capture.bat -Stage stage2b_shards -Tool cold`,
  then `uv run python -m analysis.tables --suite step2_cold`.

**Q: 2b lowers the image size and re-encodes the JPEGs. Won't that hurt training?**
Probably very little, and RUNBOOK §5 checks it. The model only ever sees 224 × 224.
- *Evaluation is practically unchanged.* `Resize(256)` + `CenterCrop(224)` already shrank every image to a short side
  of 256 at runtime. 2b does the same resize once, offline.
- *Training changes only for small crops.* `RandomResizedCrop` picks 8–100 % of the image area (uniformly) and scales
  the crop to 224. Large crops are downsampled either way. A crop covering fewer than 224² source pixels gets
  upsampled, which makes it blurrier. For a 512 × 384 original that happens below 26 % of the area, ~19 % of crops. For
  its 341 × 256 version it happens below 57 %, ~54 % of crops. The smallest crop is upsampled 2.7× instead of 1.8×
  (ignoring the aspect-ratio jitter). So augmentation gets a bit softer, not wrong.
- *JPEG quality 90:* the originals are already lossy JPEGs, and quality 90 adds little visible loss. Images that were
  already small are kept byte-identical.
Check: baseline converge reached 76.7 % top-1 (full val, 5 epochs). RUNBOOK §5 trains `final.toml` with seeds 0 and 1
the same way. Final also changes precision (BF16), so if accuracy drops it can't be pinned on 2b alone. In that case,
run 2b's data path through converge on its own.

**Q: Can py-spy show anything for 2b? (2026-11-15)**
Yes, and it is 2b's most useful profile. 2b only changes CPU work (what the workers read and decode), and the GPU runs
the same kernels, so nsys has nothing new to show. Warm throughput will be within noise, so py-spy is where the change
becomes visible. Run it after 2b's 5 timed runs: `tools\capture.bat -Stage stage2b_shards -Tool pyspy` (~2 min).

*Compare sample counts, not percentages.* Both captures are 30 s at 100 Hz, and the GPU sets the pace (~118 img/s in
both), so the same number of images is loaded in each. The main thread's ~2,800 samples of `loss.item()` spin-wait
don't change, and they dominate the total. So when the workers shrink, the shares of everything else shift too. The
workers' *count* is the measure. Expected change from the 1b capture (`pyspy\20261114-1738`; rough estimates):

| in 1b's workers (samples of 2,982) | 1b | 2b (expected) | why |
|---|---|---|---|
| normalise + to-float | 883 + 107 | ~0 | 2a: the transform stops at `PILToTensor` |
| file open (`Image.open(path)`, `Food101Files.__getitem__`) | 206 | replaced by tar reading: `webdataset` frames (`tar_file_iterator`, `group_by_keys`), the 1000-sample `shuffle` buffer, `Image.open(io.BytesIO(…))` in `ShardSample` | 76 large sequential files instead of 75,750 small ones |
| decode + RGB convert | 802 | ~300 | ~2.7× fewer pixels per JPEG (short side 256) |
| crop + resize (`RandomResizedCrop`) | 414 | roughly half | antialiased downscaling scales with source pixels |
| collate | 143 | ~35 | uint8: 4× fewer bytes |
| to-tensor | 42 | ~same | output is always 224 × 224 |
| **all workers** | **2,982 (~370 per worker)** | **~1,000 (~120 per worker)** | loader sweep: 3.7 → 1.2 ms per image with one worker (×0.32) |
| pin-memory thread | 274 | ~70 | pins a 9.6 MB batch instead of 38.5 MB |
| main thread | ~2,800 | ~2,800 | GPU-bound: the same spin-wait |

So the workers' share should drop from 47.8 % to roughly a quarter, with the main thread rising to ~70 %. That's the
same work done more cheaply, not a slower main thread. Ctrl+F `ShardSample`, `tariterators`, `shuffle`, `convert` and
`resize` to read each row. It also mixes 2a's effect (normalise gone) with 2b's (decode, resize, open), but those rows
don't overlap, so one 2b capture is enough. A 2a capture would isolate them, but it's optional.

What py-spy can't show is the cold-cache effect. A worker blocked on a disk read is idle, and py-spy drops idle
samples by default. Cold reads are measured by timing (`-Tool cold`, the table above), not by this profile.

### py-spy on 1b (2026-11-14)

**Q: How do I read the 1b flame graph (`pyspy\20261114-1738`)?**
py-spy draws an icicle chart. The root `all` is at the top, and each row below is one level deeper in the call stack.
A frame's width is its share of samples, and only *active* samples count: py-spy drops idle ones by default. Left to
right is not time, and the colours mean nothing. Follow a column downward to trace a call chain. Time spent in a
frame's own code is the part of its width that no child covers below it. Hover to see `(N samples, X %)`. Ctrl+F
highlights matches and shows *Matched: X %* of all samples. Divide that by the workers' 47.8 % to get a share of
loading.
In this capture, 6,235 samples from 30 s at 100 Hz:
- *Left 45 %, main thread:* `step (hpc\train.py:113)`, which is `loss.item()`, has 2,637 samples, 88 % of the thread.
  That thread was active for 2,812 of 3,000 possible samples because the CUDA driver spin-waits for the GPU
  (CONCEPTS §5, "spin-waiting looks like full CPU use"). The thread is waiting, not working. The forward launch
  (`:100`) is 2.5 %. Backward hardly shows: autograd runs it on its own C++ thread, which py-spy (Python frames only)
  can't see, and the main thread sleeps meanwhile. Loading has left the main thread (`next_batch` 0.1 %, against
  28.1 % in the baseline).
- *The narrow `threading` block, 4.4 %:* the DataLoader's pin-memory thread, which copies each finished batch into
  page-locked memory.
- *8 `spawn_main … multiprocessing-fork` columns, 47.8 %:* the workers. Each was active for ~370 of 3,000 possible
  samples (~12 %), so together they use about one core. The loader is idle most of the time, which matches 1b's data
  wait of 0.1 %.

| inside the workers | share of worker samples | baseline py-spy (share of loading) | stage that removes it |
|---|---|---|---|
| file open + JPEG decode + RGB | 33.8 % | 47 % | 2b (smaller JPEGs, sequential tar reads) |
| crop + resize | 13.9 % | 23 % | 2b (fewer pixels) |
| normalise | 29.6 % | 12 % | 2a (moved to the GPU) |
| to-float | 3.6 % | 4 % | 2a |
| to-tensor | 1.4 % | — | — |
| collate | 4.8 % | (in 14 % other) | 2a makes it ~4× cheaper (uint8) |

**Q: Why is normalise 30 % here but 12 % in the baseline?**
In the baseline, normalise ran in the main process, where PyTorch spreads one op over many intra-op threads. Those
are native threads that py-spy doesn't sample, so it only saw the shorter wall time of a parallel op. DataLoader
workers run PyTorch with one thread each, so the same op runs serially and its share grows. This settles the earlier
puzzle ("The uint8 gain is larger than py-spy's 16 %"). In the workers, 2a's target is normalise + to-float + most of
collate ≈ 37 %, close to the loader sweep's −40 % CPU per image.

**Q: I zoomed into one worker (process 13028). `__getitem__` shows 3.5 %. Is that open + `convert("RGB")` + the
transforms?**
No, only the transforms, and 3.5 % is a share of the whole file, not of this worker. Two rules:
1. *py-spy makes a separate frame for each line of a function.* `__getitem__` (`hpc\data\vision.py`) appears three
   times side by side: `:72` is `Image.open`, `:73` is `im.convert("RGB")` (the JPEG is decoded here: PIL opens lazily
   and `convert` → `load (PIL\ImageFile.py:425)` does the decoding), and `:74` is `self.transform(img)`. The 3.5 % is
   `:74` alone. All of `__getitem__` is the three added together: 0.4 + 1.4 + 3.5 ≈ 5.3 %.
2. *Percentages always count all 6,235 samples,* including the main thread, the pin-memory thread and the 8 workers,
   even when you are zoomed in. This worker has 359 samples (5.8 %). To get a share of the worker, divide by 359. To
   get seconds, divide samples by the rate (100/s).
When zoomed, the greyed-out bars at the top (`all`, `process 18004`, `process 13028`, `spawn_main`, …) are the
ancestors of the frame you zoomed into.

What the zoomed worker shows:

| frame in the zoomed view | line of code | samples | of this worker | CPU time in 30 s |
|---|---|---|---|---|
| `__getitem__ (vision.py:72)` → `open (PIL\Image.py:3654)` | `Image.open(path)` | 22 | 6 % | 0.2 s |
| `__getitem__ (vision.py:73)` → `convert` → `load` | `im.convert("RGB")`: the JPEG decode | 86 | 24 % | 0.9 s |
| `__getitem__ (vision.py:74)` → `forward (_container.py:52)` | `self.transform(img)`, the `v2.Compose` | 218 | 61 % | 2.2 s |
| ↳ `transform (_misc.py:174)` → `normalize_image (_misc.py:65, :67)` | `v2.Normalize` | 107 | 30 % | 1.1 s |
| ↳ `transform (_geometry.py:319)` → … → `resize (PIL\Image.py:2440)` | `v2.RandomResizedCrop` (crop + resize in PIL) | 68 | 19 % | 0.7 s |
| ↳ `transform (_misc.py:322)` → `to_dtype_image (_misc.py:304)` | `v2.ToDtype(float32)` | 16 | 4 % | 0.2 s |
| ↳ the small rest (`_transform.py:64`, flip, `PILToTensor`) | v2 dispatch overhead | 27 | 8 % | 0.3 s |
| `fetch (fetch.py:57)` → `default_collate` → `collate_tensor_fn` (the narrow right-hand column) | stacks 64 images into one batch | 19 | 5 % | 0.2 s |

Small labels such as `..79)` → `copy (PIL\Image.py:1363)` belong to `convert`: the JPEG is already RGB, so
`convert("RGB")` only copies it after decoding. Hover any truncated label to see its full name.
In total this worker ran for 359 samples = 3.6 s of the 30 s (~12 %), and the transforms took 2.2 s (~7 % of the
window). 3.5 % of samples is not 3.5 % of the time. The worker is idle the rest of the time, waiting for the training
process to ask for another batch.

**Q: So 2a and 2b won't improve the timing much, because 1b already prefetches on a side stream? Then what are they
for? Only to make the CPU side faster?**
On this laptop, with a warm cache, yes: expect both to be within noise. That result is still worth reporting:
- *It is the overlap bound and Amdahl at work* (L5 §8.2, P §1.2). Once loading is hidden behind compute, it is off the
  critical path, and making it faster gives the step nothing. The py-spy capture shows this directly: each worker is
  active for only ~12 % of the window, and the main thread spends 88 % of its samples waiting for the GPU in
  `loss.item()`. A within-noise result confirms that prediction.
Where they do matter:
1. *Spare loader capacity for a faster GPU.* Loader CPU time per image (one worker, from the sweep): files + float
   3.7 ms, uint8 2.2 ms, shards 1.2 ms. At the ~450 img/s estimated for the end of the ladder, that is ~1.7, ~1.0 and
   ~0.5 cores. Our laptop has cores to spare, so it hardly matters here. On a server where many fast GPUs share the
   CPUs, decoding on the CPU is often the real bottleneck (the reason DALI and FFCV exist).
2. *Storage that is not a warm cache.* Food-101 (3.6 GiB) fits in RAM, so every timed run reads from the page cache.
   A dataset larger than RAM (ImageNet is ~140 GB), an HDD or network storage makes every epoch cold. Then 2b's few
   large sequential reads, at half the bytes, beat 75,750 small random file opens.
3. *CPU power on a shared budget.* The laptop's CPU and GPU share one power budget, and in 1a less CPU work came with
   a higher GPU clock. Check `cpu_pct_mean`, `power_limit_mean_w` and `sm_clock_median` in the 2a/2b rows.
A cheap way to show the gain on this machine (optional, not in the RUNBOOK): feed the final config with too few
workers, e.g. `--set data.num_workers=1`. One worker supplies ~270 img/s with files + float, ~450 with uint8 and ~830
with shards (1 ÷ CPU time per image), so only the shards path keeps up with a ~450 img/s GPU.

**Q: 2b helps when the dataset is too large for RAM. How does 2a help in our case, given 1a and 1b?**
Throughput gains almost nothing, because 1b already hides the copy and 1a's 8 workers are mostly idle. What 2a does
improve:
1. *Worker CPU.* It moves normalise (30 % of worker samples in the 1b py-spy) and to-float (4 %) to the GPU, and it
   makes collate (5 %) and the pin-memory thread's copy ~4× cheaper. Expect ~35–40 % less CPU per image (loader sweep:
   3.7 → 2.2 ms). The workers go from ~12 % to ~7–8 % active, from about one core in total to ~0.6.
2. *RAM held by queued batches.* With 8 workers × `prefetch_factor = 4`, up to 32 batches wait in shared memory:
   ~1.2 GB as float32, ~0.3 GB as uint8. That leaves more RAM for the page cache that holds the dataset.
3. *Possibly the GPU clock* (the CPU and GPU share one power budget): check `power_limit_mean_w` and
   `sm_clock_median`.
The GPU side costs ~1 ms per step (the cast, `sub_` and `div_` kernels, on the prefetch stream), so expect samples/s
within ±0.2 %.
Why the gain disappears: 1b already fixed the problem 2a would have fixed. Without 1b, the pageable copy took ~16 ms
per step on the compute stream. A 4× smaller copy would have saved ~12 ms of a ~570 ms step, roughly 2 % (an
estimate). With 1b first, the copy is hidden and 2a's byte saving has nothing left to win. A stage's gain depends on
what came before it in the ladder. Report 2a as a CPU and memory efficiency stage. Its evidence is `cpu_pct_mean`,
CPU per image, and H2D bytes per step in nsys (38.5 → 9.6 MB), not samples/s.

## Stage 3a: nosync (2026-11-15)

Timed: 142.1 img/s median (cv 3.7 %) vs 2b 117.5 (cv 0.1 %). `analysis.tables --stage`: **step x 1.21**, measurable;
×1.78 vs baseline. Capture `stage3a_nosync/resnet50/nsys/20261115-1321`.

**Q: There's no `cudaStreamSynchronize` any more, but the NVTX row still shows step 513 ms and fwd 315 ms. Aren't those
ranges just kernel launches?**
They are launches, but a launch can block. `cudaLaunchKernel` puts the kernel in the stream's queue and returns at
once, as long as the queue has room. The queue is finite, and a step launches 717 kernels. Once `loss.item()` is gone,
nothing holds the CPU back, so within a step or two it fills the queue. From then on, every launch waits until the GPU
finishes an older kernel and frees a slot. That's back-pressure: a bounded producer–consumer queue runs at the speed of
the slower side, here the GPU. So each CPU range lasts as long as the GPU takes to drain the work queued ahead of it.
CPU `fwd` (315 and 344 ms) is about as long as the GPU's backward (suite `bwd_ms_mean` 301 ms), which is what sits in
the queue ahead of it. CPU `step` ≈ GPU step.

The evidence is in the capture:
- `notes.md`: *kernel launches per step 717, ~544 µs of CPU each*. In 1b the forward's launches took 13 ms in all
  (Attachment 2: `fwd [13.349 ms]`, `bwd [21.399 ms]`), so ~544 µs is time spent blocked inside the launch call.
  *Longest kernel queue wait 820 ms*: a kernel sat in the queue for up to ~1.8 GPU steps between launch and start.
  The CPU runs 1–2 steps ahead of the GPU.
- The short red *Blocked State* segments between the launches on `python.exe` are those waits. The same pattern
  shows on the autograd thread (`torch_cpu.dll`) during backward, while the main thread waits for it (*Alert by thread
  id [195 ms]*). Hover a segment for the call.
- 1b had the same waiting in one piece: launch in ~35 ms, then ~500 ms inside a green `cudaStreamSynchronize`,
  *running*, because the driver spin-waits (CONCEPTS §5). 3a cuts the wait into many small sleeps. That's why
  `cpu_pct_mean` fell from 10.1 to 4.4 %.

The bottleneck is read off the GPU rows, not the CPU ranges: the kernel row is solid, and GPU busy is 100 %.

**Q: The Events View shows step 10 [530 ms] with fwd 175 ms, bwd 1.536 µs and opt 8.3 ms. Where did backward go?**
That list has *GPU* and *Context = Stream 7* columns: it shows the NVTX ranges *projected onto the GPU*. Each range
covers only the GPU work that its own thread launched inside it. Backward's kernels are launched by the autograd
engine's thread (`torch_cpu.dll`, which has its own cuDNN and cuBLAS rows), not by the main thread. Inside the main
thread's `bwd`, the only launch is the one-element fill that seeds `loss.backward()`: 1.5 µs. The unlabelled ~346 ms
between bwd and opt in step 10 is the GPU running backward. That's why `notes.md` computes backward as
step − fwd − opt − h2d, and why ncu never filters by NVTX range.

**Q: `notes.md` says GPU ms per step (projected) 1,127.5, ×2.04 vs 2a. Did the GPU get slower?**
No. That number is wrong from 3a onwards. It projects the CPU `step` range onto the GPU across all streams. With the CPU
1–2 steps ahead, step N's range also launches the side-stream copy and normalise for batch N+1. Those run on the free
side stream at once, while the main stream is still 1–2 steps behind. So the projection stretches from that early copy
to the end of step N's optimizer, about 2.5 steps. The per-category percentages (convolutions 22 %, BatchNorm 9 %) use
it as their denominator, so they're too low. The ms per step for each category (252, 104, 16) and for fwd and opt are
fine: those ranges launch only on the main stream. The GPU step comes from the suite: `gpu_step_ms_p50` 459 ms
(2b: 543.5).

**Q: The ceiling for removing the sync was ~1.002×. How is 3a 1.21×?**
A result far above its ceiling means something else changed too (P §32 V1, as in 1a). Two things did:
1. *3a sets two keys.* `cudnn_benchmark = true` comes with the sync removal: on the first step, cuDNN times several
   algorithms for each convolution shape and keeps the fastest. The kernel set changed. Kernels per step went from 679
   to 717. `wgrad_alg0_engine` (1b's #2, 8.1 % of GPU time) and `dgrad_engine` (#5) dropped out of the top 5.
   `scudnn_128x64_stridedB_small` went from 21 to 27 launches per step, and a split-K variant appeared (14 per step).
   They are still FP32 on CUDA cores (`scudnn`); tensor cores start in 3b. The gain is mostly in backward, where
   wgrad and dgrad run.
2. *The GPU memory clock changed* (NVML `mem_clock_median`). All 25 runs from the baseline to 2b ran at 5,471 MHz, as
   did all 42 step-1 runs, every one with the sync and without autotuning. 3a's repeats 0, 1, 3 and 4 ran at
   7,001 MHz (×1.28 memory bandwidth); repeat 2 stayed at 5,471:

| runs | mem clock MHz | SM clock MHz | img/s | fwd / bwd / opt ms (suite) |
|---|---|---|---|---|
| 2b, all 5 | 5,471 | 1,779 | 117.5 | 170.1 / 364.5 / 8.30 |
| 3a r2 | 5,471 | 1,755 | 131.4 | 161.3 / 318.2 / 7.55 |
| 3a r0, r1, r3, r4 | 7,001 | 1,545–1,635 | 138.7–144.5 | ~147 / ~297 / ~6.6 |

The optimizer is a clean marker. It is memory-bound elementwise work that `cudnn_benchmark` doesn't touch, and it
goes from 8.30 to ~6.6 ms (×0.80), close to 5,471 / 7,001 = 0.78. The SM clock *fell* by ~10 %, because the faster
memory draws more of the same ~50 W cap. So 3a's own change, at the old memory clock, is at most about
131.4 / 117.5 = 1.12×, and the rest comes from the memory clock. "At most", because r2's optimizer time (7.55 ms)
suggests part of that run already ran at 7,001. The 3.7 % cv (above the ~3 % target) is the memory clock flipping
between runs. Why the driver raises it in 3a isn't known yet. 67 runs with the sync stayed at 5,471, while 3a went to
7,001 in 4 runs out of 5.

**Q: How do I separate the two keys and find what moves the memory clock?**
Two diagnostic runs, each with one of 3a's keys switched back, into the `adhoc` suite (not `stages`), ~2.5 min each,
under the full protocol (no `--force`). Machine idle, after `uv run python -m tools.warm_cache`:
```
uv run python -m hpc.train --config configs/resnet50/stage3a_nosync.toml --suite adhoc --repeat 0 --set compute.sync_every_step=true
uv run python -m hpc.train --config configs/resnet50/stage3a_nosync.toml --suite adhoc --repeat 0 --set compute.cudnn_benchmark=false
uv run python -m tools.query_results --suite adhoc --cols samples_per_s mem_clock_median sm_clock_median fwd_ms_mean bwd_ms_mean opt_ms_mean compute.sync_every_step compute.cudnn_benchmark
```
The first is 2b plus autotuning (sync kept); the second is 2b plus no sync (no autotuning). Run each twice
(`--repeat 1`), because the memory clock flips. Read `mem_clock_median` first: whichever key brings 7,001 MHz is the
trigger. Then compare img/s at equal memory clock: that's each key's own share.

**Q: Do we need Nsight Compute for 3a?**
Not to explain 3a. The suite (bwd −63 ms) and nsys (the kernel names changed, `wgrad_alg0_engine` and `dgrad_engine`
left the top 5) already show what it bought. GUIDE §6 lists nsys only for 3a. One short ncu run is still worth doing,
as the "before" for 3b. 3b's ncu ×3 will compare its tensor-core convolutions with the convolutions they replace, and
since 3a's autotuning swapped those kernels, the baseline and 1b reports no longer describe them. ncu also runs at
locked clocks, so it shows the algorithm effect without the memory-clock flip. Only the convolutions are needed: `add`,
ReLU backward and BatchNorm are unchanged since the baseline, and their 1b reports still hold.
```
tools\capture.bat -Stage stage3a_nosync -Tool ncu
tools\capture.bat -Stage stage3a_nosync -Tool ncu -Kernels stridedB_small,splitK_interior,<top backward-weight kernel>
```
The first command lists the top kernels of the latest nsys capture. Pick the stems from that list: `stridedB_small`
and `splitK_interior` are in 3a's top 5. The third stem is whatever now does the weight gradient (if `wgrad_alg0_engine`
is still in the list, `wgrad`). For each kernel, read SOL (SM % vs memory %), the roofline dot, and the occupancy
limiter, and compare them with 1b's wgrad (SM 53 %, L2 66 %, occupancy 33 %).

**Q: What do 3b and 3c fix? Do they raise the kernels' arithmetic intensity?**
Arithmetic intensity = FLOPs ÷ DRAM bytes of a kernel (P §21). Each stage moves the dot or the roof differently
(measured peaks; DRAM roof 227 GB/s; CONCEPTS §6):

| stage | FLOPs | bytes | intensity | roof | what it fixes | what it doesn't |
|---|---|---|---|---|---|---|
| 3a (done) | same | can change (another algorithm, e.g. split-K writes partial sums) | not the goal | same | better FP32 algorithms: dots move *up* | still CUDA cores, tensor pipe 0 |
| 3b TF32 | same | same (FP32 stays in memory) | **unchanged** | flat roof ×2.5 for convs and GEMMs (8.95 → 22.25 TFLOP/s); ridge 39 → 98 FLOP/B | convolutions on tensor cores (1b: FMA 42 %, tensor 0) | memory-bound kernels (add, ReLU, BatchNorm: ~45 % of GPU time) don't change. Conv dots left of 98 FLOP/B become memory-bound. NCHW may add transpose kernels (4a) |
| 3c BF16 | same | ~half (BF16 activations; weights cast) | **×2** | BF16 roof 43.5; ridge 191 | memory-bound kernels: on the slanted roof, time ∝ bytes, so ~2× faster. Convs: BF16 tensor cores, 2× the TF32 roof | new cast kernels; FP32 master weights and optimizer; BatchNorm statistics in FP32. Hence "well below 2×" (L3 §4) |

Per kernel, from the 1b ncu reports:
- `add` (I 0.17, on the slanted roof): 3b doesn't move it. 3c gives the same 2 FLOPs on 6 bytes instead of 12, so
  I = 0.33 and about half the time.
- ReLU backward (0 FLOPs, 96 % DRAM): 3b nothing. 3c halves the bytes, so about half the time.
- `wgrad` (I ≈ 160, ~40 % of the FP32 roof, L2 66 %, occupancy 33 %): right of the TF32 ridge (98), so 3b's
  higher roof is usable. 66 % L2 caps a TF32-only gain at ~1.5× (1 / 0.66). 3c halves its L2 and DRAM bytes as
  well (I → ~320, still right of 191).

What this predicts (rough, from 1b's shares; the suite decides):
- 3b: convolutions + GEMMs ≈ 55 % of GPU time, 1.3–1.8× faster (capped by their memory %). Amdahl gives
  1 / (0.45 + 0.55 / 1.3) ≈ 1.15× to 1 / (0.45 + 0.55 / 1.8) ≈ 1.33×.
- 3c over 3b: the memory-bound ~45 % gets up to ~2× faster, the convs up to ~2× more, minus the cast kernels.
- The memory clock will matter more from here on, because 3b leaves the memory-bound part as the larger share. Check
  `mem_clock_median` in every stage from now on (CONCEPTS §5).

**Q: The ncu step-1 list is out. Which stems for 3a?**
`tools\capture.bat -Stage stage3a_nosync -Tool ncu -Kernels splitK_interior,stridedB_small,bn_bw_1C11`. These are
the top-5 kernels that no ncu capture has profiled yet. The rule is to rank by GPU time first, then profile the top
(P §18), and skip any kernel that is unchanged and already profiled:

| 3a top 5 | profiled before? | profile now? |
|---|---|---|
| `CUDAFunctor_add` 9.1 % | baseline and 1b (identical kernel and sizes; ncu locks clocks) | no |
| `scudnn_128x64_stridedB_small` 7.9 % | never (the baseline's 4th stem caught `…_128x64_relu_xregs_large`) | **yes** |
| ReLU backward (`threshold_kernel_impl`) 7.9 % | 1b | no |
| `bn_bw_1C11_kernel_new` 6.8 % (+ its 32-thread variant 5.6 %) | never | **yes**: BatchNorm is ~19 % of GPU time (bw 6.8 + 5.6, fw 4.1 + 2.9), and it is 3c's and 4b's target |
| `scudnn_128x64_stridedB_splitK_interior` 6.6 % | new in 3a | **yes** |

*(Corrected 2026-11-15: a first answer suggested `relu_small` (#6, 5.9 %) as the third stem, choosing "every
convolution family" over the time ranking. `bn_bw_1C11` ranks higher and has never been profiled.)*
Compared with 1b's capture (`nsys\20261114-1600`), the autotuner reshuffled the convolutions:

| kernel | 1b: % of GPU, per step | 3a: % of GPU, per step | role (likely) |
|---|---|---|---|
| `wgrad_alg0_engine` (4 variants) | 18.8 %, 15 + 13 + 7 + 3 | 2.3 %, 7 | weight gradient. Only `<128, 6, 8, 3, 3, 5>` is left, the variant the baseline and 1b ncu profiled (register-limited, 33 % occupancy); it dropped from 13 to 7 launches per step |
| `scudnn_128x64_stridedB_splitK_interior` | — | 6.6 %, 14 | **new**: split-K implicit GEMM, typical for weight gradients |
| `dgrad_engine` | 6.9 %, 20 | 2.6 %, 7 | input gradient |
| `scudnn_128x64_stridedB_small` | 6.8 %, 21 | 7.9 %, 27 | took over more layers |
| `scudnn_128x128_relu_small` | 7.0 %, 33 | 5.9 %, 23 | forward convolutions |
| `scudnn_winograd_128x128…` | — | 3.0 %, 9 | **new**: Winograd 3×3 (fewer multiplies than the direct method) |
| `ampere_sgemm_128x128_nt`, `precomputed_convolve_sgemm` | — | 2.2 % / 2.1 %, 17 / 8 | **new**: GEMM-based convolutions |

All are still FP32 on CUDA cores (`scudnn`, `sgemm`): the tensor pipe should read 0, which is exactly what 3b changes.
The stems are regexes on the demangled name, and ncu profiles the *first* matching launch (any layer). `bn_bw_1C11`
matches both BatchNorm-backward variants. Optional fourth stem: `winograd` (#10, 3.0 %). Its ncu FLOP count will come out *below*
the nominal convolution FLOPs, while the suite's `achieved_tflops` counts nominal FLOPs (FlopCounterMode). So for
Winograd layers, that number is "effective", not executed.
Read each report as in 1b: SOL (SM % vs memory %, and which memory unit), roofline dot (I, FLOP/s), pipes (FMA vs
tensor), occupancy limiter. Compare `splitK_interior` against 1b's wgrad (SM 53 %, L2 66 %, DRAM 13 %, occupancy 33 %,
I ≈ 160, ~6 TFLOP/s). Compare `stridedB_small` against the baseline's forward `scudnn` (SM 73 %, memory 55 %).
`bn_bw_1C11` is expected memory-bound, like `add`: DRAM near its roof and a dot on the slanted line. If so, only 3c
(fewer bytes) and 4b (fusion) can help it. FLOPs from the command line: GUIDE §5 Step 4.
`cudnn_benchmark` times algorithms afresh in every process, so the ncu run may pick a different kernel for some layer
than the nsys run did. If a stem reports no kernel, re-run with another stem from the list.

## Stages 3b and 3c (2026-11-15, before timing)

**Q: In Nsight Systems for 3b and 3c, do I only need *Tensor Active* and the top kernels?**
Mostly yes. They show the stage's mechanism. Add three quick checks:

| look at | 3b (TF32) expected | 3c (BF16) expected |
|---|---|---|
| *Stats System View → CUDA GPU Kernel Summary* (top kernels) | conv and GEMM kernels renamed: `scudnn` / `sgemm` give way to tensor-core names (typically containing `tf32`, `xmma`, `s1688` or `tensorop`). Transpose kernels (NCHW ↔ NHWC) may appear: 4a's target. `add`, ReLU and BatchNorm keep the same names and times | conv names with `bf16`. Elementwise and BatchNorm kernels templated on `c10::BFloat16` and shorter (half the bytes). New cast/copy kernels (float ↔ BFloat16, mostly the weights, every step) |
| *GPU Metrics → Tensor Active* | bursts during the convolutions in fwd and bwd; 0 during BatchNorm and elementwise. The gaps between bursts *are* the Amdahl part 3b can't speed up | bursts shorter; the 0-stretches now a larger share of the step |
| GPU busy / gaps (`notes.md`, CUDA HW row) | still ~100 %, no gaps. The GPU step shrinks, but launches (~35 ms per step in 1b) and loader supply (shards 4,859 img/s) stay far above demand | same; check `load share` stays ~0 |
| time shares | for "why not 2.5×" | for "why ~1.8× and not 2×": convs vs elementwise + BatchNorm + casts |
| `mem_clock_median` (suite, not nsys) | check it, as since 3a (CONCEPTS §5) | same |

For the shares, use the *Time %* column of the GUI's kernel summary, or the per-step **ms** values in `notes.md`. Not
`notes.md`'s percentages: since 3a they divide by the inflated "GPU ms per step (projected)" (see Stage 3a), so they
come out about 2.5× too low.
Speed still comes only from the suite (`analysis.tables --stage`, `fwd_ms_mean` / `bwd_ms_mean`), and the per-kernel
"why" from ncu ×3 on the new tensor-core kernels (GUIDE §6). Take the stems from this stage's own nsys list, because
the names change.

**Q: Can I skip nsys for 3b/3c, take 3a's top kernels and run ncu on them (SOL, roofline, tensor, occupancy)?**
For 3a itself, yes. That's the 3a command above, and those four sections are the right ones. For 3b and 3c, no: the
convolution kernels are *replaced*, not sped up. 3a's stems (`stridedB_small`, `splitK_interior`) would then match no
launch, or a leftover FP32 kernel in some layer, which shows Tensor 0 and wrongly suggests TF32 isn't used. The ranking
also changes: once the convolutions shrink, BatchNorm and the elementwise kernels move up. `-Tool ncu` without
`-Kernels` lists from *this* stage's latest nsys capture, and it stops with "run -Tool nsys first" if there is none.
So per stage: suite → nsys (~2–3 min: kernel list, *Tensor Active*, time shares) → ncu step-1 list → ncu ×3. The
kernels that keep their names (`CUDAFunctor_add`, ReLU, BatchNorm) still match 3a's stems in 3b, but 3b doesn't change
them, so there's nothing to re-profile. In 3c they run on BFloat16, which is worth one report (e.g. `CUDAFunctor_add`:
the same dot at twice the intensity).
Reading a tensor-core kernel: the *Overview* roofline and the GUIDE §5 FLOP loop count only FP32 CUDA-core
instructions (FFMA/FADD/FMUL). A TF32 or BF16 convolution would show almost no FLOP/s there. Switch the roofline
drop-down to *Hierarchical Roofline (Tensor Core)* (GUIDE §5), and read *Pipe Utilization → Tensor (All)* instead of
FMA. In xmma-style names, `fprop` / `dgrad` / `wgrad` say which pass a kernel belongs to, so the "before" for each one
is 3a's kernel in the same role.

**Timed (2026-11-15):** 3b 179.0 img/s median (cv 2.2 %), **step x 1.26** over 3a, inside the predicted 1.15–1.33×.
3c 338.9 img/s (cv 0.6 %), **step x 1.89** over 3b; ×4.25 vs baseline. `mem_clock_median` was 7,801 MHz in every 3b and 3c
run (3a: a 7,001 / 5,471 mix), so 3b's step x includes some memory-clock gain (CONCEPTS §5). Suite phases
(fwd / bwd / opt ms): 3a 149.6 / 301.4 / 6.8, 3b 119.0 / 228.3 / 6.0, 3c 67.0 / 115.6 / 6.2. Captures: 3b
`nsys\20261115-1742`, 3c `nsys\20261115-1809`.
Two `notes.md` rows read oddly. Both come from how the script buckets GPU time: by the cuDNN / cuBLAS *API call* that
launched a kernel, not by kernel name.
- 3b *cuBLAS GEMMs* 15.9 → 58.6 ms. Some TF32 convolutions likely go through cuBLAS (the FC layer alone doesn't get
  3.7× slower).
- 3c *cuDNN BatchNorm* 0.0. With BF16 inputs and FP32 weights, PyTorch runs its own BatchNorm kernels
  (`batch_norm_backward_kernel`, `batch_norm_transform_input_kernel`) instead of cuDNN's, so they fall outside both
  buckets. Kernels per step 733 → 959: autocast's float ↔ BFloat16 casts.

**Q: The ncu step-1 lists for 3a, 3b and 3c are out. Which kernels for each stage, and why?**
Rule: rank by time, then profile the top kernels that no report has covered yet (a kernel already profiled with the
same name and sizes gives the same report, because ncu locks clocks). Then add the kernel that shows the stage's
mechanism (GUIDE §6), even if it's outside the top 5.

| stage | run | why | skip (already covered) |
|---|---|---|---|
| 3a | `-Kernels splitK_interior,stridedB_small,bn_bw_1C11` | the unprofiled top-5 kernels (see Stage 3a). FP32 "before" for 3b's tensor-core convs; cuDNN BatchNorm never profiled | `CUDAFunctor_add`, ReLU bwd (1b) |
| 3b | `-Kernels nchwToNhwc,<top TF32 conv>,<a TF32 wgrad conv>` | `nchwToNhwc` is the one *new* top-5 kernel (7.9 %, 146/step): cuDNN converting NCHW tensors to the NHWC layout its tensor-core kernels want. A pure copy (0 FLOPs), and 4a's target. The TF32 conv is 3b's mechanism: *Tensor (All)* > 0, FMA down, dot on the *Tensor Core* roofline. The wgrad one compares with 3a's `splitK_interior` | `CUDAFunctor_add`, ReLU bwd (FP32, unchanged since 1b), `bn_bw_1C11` (3a) |
| 3c | `-Kernels batch_norm_backward_kernel,CUDAFunctor_add,<top BF16 conv>` | `batch_norm_backward_kernel` is #1 (15.5 %) and new (PyTorch's BF16 BatchNorm). `CUDAFunctor_add` now runs on `c10::BFloat16`: the cleanest test of "3c halves the bytes". Its first launch is the same layer-1 add as 1b's report (51.4 M elements), so expect I 0.17 → 0.33 and ~2.6 → ~1.3 ms. The BF16 conv shows the tensor pipe in BF16 | `nchwToNhwc` (3b; the same copy on half the bytes, and 4a removes it), ReLU bwd and `batch_norm_transform_input_kernel` (memory-bound like `add`: the add report stands for them) |

The convolutions are no longer in the 3b and 3c top 5. That is itself the result: tensor cores made them cheaper than
the memory-bound kernels around them (Amdahl, P §1.2). Their names come from the GUI: open the stage's nsys report
→ *Stats System View → CUDA GPU Kernel Summary*, and take the first kernel down the list that isn't elementwise,
`batch_norm`, `bn_`, `nchwToNhwc` / `nhwcToNchw`, clamp or copy. Tensor-core names typically contain `xmma`, `tensorop`,
`s1688` / `s16816`, `tf32` / `bf16`, often with the pass (`fprop` / `dgrad` / `wgrad`). Stem = letters, digits and `_`
only, e.g. `xmma_wgrad`.
Caveat: ncu takes the *first* matching launch. For `nchwToNhwc` that may be a small weight transform. If the report's
duration is only a few µs, it is launch-bound and won't reach the memory roof, so judge it by its grid size before
drawing conclusions.

**Q: To show a speedup, shouldn't we compare the *same* kernel before and after? How does comparing different kernels
make sense?**
What must stay the same is the *work*, not the kernel. 3a's autotuning, 3b and 3c change *which* kernel does a
convolution: TF32 can't make `scudnn_128x64_…` faster, because cuDNN swaps it for a tensor-core kernel. A kernel that a
stage leaves in place gives the same ncu report (locked clocks), which is why those get skipped. So the comparison is
the same operation done by the old and the new implementation, at three levels:

| level | same work | tool | what it gives |
|---|---|---|---|
| step | one training step | suite (`analysis.tables --stage`) | **the** speedup (3b 1.26×, 3c 1.89×) |
| phase / role | fwd, bwd; all conv / BatchNorm / elementwise kernels of a step | suite `fwd_ms_mean`, `bwd_ms_mean` (3a → 3b → 3c: bwd 301 → 228 → 116 ms); nsys per-role ms per step | where the step's time went: Amdahl |
| one operation | one layer, one pass (e.g. a 3×3 conv's weight gradient) | ncu: old kernel vs new kernel | that operation's speedup (duration ratio) and *why* (SOL, pipes FMA → Tensor, roofline, occupancy) |

Your concern applies to the ncu level. The stem picks the *first* matching launch, which can be a different layer in
each stage. Before comparing durations, check it's the same operation:
- same pass: `fprop` / `dgrad` / `wgrad` in the name, or the role from the 3a table;
- same FLOPs: FLOP/s × duration (FP32: the GUIDE §5 FLOP loop; tensor-core kernels: hover the dot on the *Tensor Core*
  roofline). At batch 64, every bottleneck 3×3 conv in ResNet-50 is 14.8 GFLOP per pass (64·56²·64·64·9·2 =
  64·28²·128·128·9·2 = …), so equal FLOPs means the same kind of layer.

If the FLOPs differ, compare only the rate-type numbers (SOL %, pipe %, arithmetic intensity, % of roof). Those describe
the implementation whatever the layer. Durations are then not a speedup. The exact pair in this ladder is
`CUDAFunctor_add`: its first launch is the layer-1 residual add (51.4 M elements) in 1b and in 3c, so FP32 vs
BFloat16 is the same operation. Duration, bytes and intensity compare directly.

**Q: So does ncu for 3b and 3c make sense at all?**
Yes, if each report answers a *why* question that the suite and nsys can't. ncu is not for *how much faster*: the
suite gives that (1.26×, 1.89×), and nsys gives where the time went. nsys already shows that the tensor cores are used
(*Tensor Active*, `tf32` / `bf16` names), that transposes appeared (`nchwToNhwc`, 146–158 per step), and that
BatchNorm moved to PyTorch's own kernels. What only ncu can say is what limits each new kernel. That decides which
later stage can still help (P §19.2: ncu answers "memory- or compute-bound, and did the stage move it?"). This refines
the table above: one essential kernel for 3b, three for 3c.

| stage | question | kernel | reading → consequence |
|---|---|---|---|
| 3b | Why only 1.26× when the TF32/FP32 peak ratio is 2.5×? What limits the convolutions now? | the top TF32 conv (+ the 3a conv of the same pass with matching FLOPs, for the pair) | tensor pipe high, SM near peak → compute-bound at TF32, so 3c's 2× BF16 roof helps. Memory / L2 high → bytes are the limit, so 3c (half the bytes) and 4a (no transposes) help |
| 3b, optional | is the transpose at the memory roof, or launch-bound (many small copies)? | `nchwToNhwc` | either way 4a (channels_last) removes it, so it can be skipped |
| 3c | Is PyTorch's BF16 BatchNorm backward (#1, 15.5 %) efficient? | `batch_norm_backward_kernel` | DRAM near the roof → only fewer passes over memory help (4b fusion). Far below the roof (occupancy, reduction) → the implementation is the problem, and 4b's generated kernel can beat it even before fusing |
| 3c | Did BF16 really halve the bytes? (the same-operation pair) | `CUDAFunctor_add` | vs 1b's report: I 0.17 → 0.33, DRAM % about the same, duration ~half |
| 3c | What limits the BF16 convolutions? | the top BF16 conv | as for 3b, against the BF16 roof (43.5 TFLOP/s, ridge 191) |

It would *not* make sense to read speed off ncu durations: replay at locked clocks, one launch, and possibly a
different layer. Nor to profile kernels a stage didn't change, or a pure copy that the next stage deletes anyway.

## Stage 4a: channels_last (2026-11-17)

Timed: 413.4 img/s median (cv 0.3 %) vs 3c 338.9 → **step x 1.22**, measurable; ×5.19 vs baseline. A clean step: memory
clock 7,801 MHz and SM clock ~1,555 MHz in both stages. Suite phases (fwd / bwd / opt ms): 3c 67.0 / 115.6 / 6.2 →
4a 56.9 / 92.3 / 5.8; `gpu_step_ms_p50` 188 → 155. Capture `nsys\20261115-1858`.

**Q: What was the bottleneck in 3c that led to 4a?**
The GPU was still ~98 % busy, so kernels were the limit. 3c's #2 kernel was `nchwToNhwcKernel`: 10.3 % of GPU time,
158 launches per step, **0 FLOPs**. The tensor-core convolutions (since 3b: 146 per step at 7.9 %) want NHWC, with each
pixel's channels contiguous, because the channels form the inner dimension of the implicit GEMM. PyTorch's tensors
were NCHW, so inside every convolution call cuDNN first copied the input (and the weights, and in backward the
gradients) into NHWC, and converted results back (`nhwcToNchw`, further down the list). That's pure data movement
around every convolution: memory traffic that does no maths. FP32 `scudnn` kernels (3a) worked on NCHW directly, which
is why the transposes only appeared with tensor cores.
Ceiling before timing (P §32 V1): deleting `nchwToNhwc` alone gives 1 / (1 − 0.103) ≈ 1.11×, plus `nhwcToNchw`'s share.

**Q: What does 4a change?**
One key, `compute.channels_last = true`. The model's weights are converted once (`model.to(memory_format=
torch.channels_last)`, `hpc/models.py`), and every batch is made NHWC on the GPU (`ToDevice`, `hpc/data/vision.py`).
After that, NHWC propagates: a convolution on NHWC input returns NHWC, and BatchNorm, ReLU and add keep their input's
layout. Same values, same FLOPs, a different order in memory. So cuDNN has nothing to convert, and it can also pick
kernels written for NHWC.

**Q: How do I check it in Nsight Systems?**
1. *Stats System View → CUDA GPU Kernel Summary*, type `nchwToNhwc` (then `nhwcToNchw`) in the name filter, in both
   the 3c and 4a reports. 3c: 158 per step. 4a: gone (it isn't in 4a's top 5 at all).
2. `notes.md`: kernels per step 959 → 900. *cuDNN convolutions ms* 90.2 → 55.8 (×0.62): this bucket is the GPU time
   launched inside cuDNN calls, so the transposes cuDNN ran were counted there. cuBLAS 28.3 → 20.7.
3. BatchNorm's kernel names change to `…_channels_last_kernel` (`batch_norm_backward_elemt_channels_last`,
   `…_reduce_channels_last`, `batch_norm_transform_input_channels_last`). That proves the tensors stay NHWC through the
   whole block, not only at the convolutions.
4. Timeline: zoom into one convolution in the forward. 3c shows transpose → conv kernel (→ transpose back). 4a shows
   the conv kernel followed directly by BatchNorm, and the *Tensor Active* bursts sit closer together.

**Q: 1.22× is above the ~1.11× ceiling. Where did the rest come from?**
Absolute GPU ms per step (kernel time % × the suite's GPU step) of the kernels that didn't change are flat:
`add` 17.9 → 17.7, ReLU backward 15.6 → 15.0, BatchNorm backward 29.1 → 29.7 (one kernel in 3c, elemt + reduce in 4a),
BatchNorm forward-apply 10.7 → 9.9. The whole saving, 188 − 155 = 33 ms, happens inside the convolution calls:
`nchwToNhwc` ~19 ms, plus `nhwcToNchw` and faster NHWC-native conv kernels (cuDNN bucket −34 ms, cuBLAS −8 ms). The
ceiling counted only the most visible transpose.

**Q: Do we need ncu for 4a?**
No (GUIDE §6: nsys only). 4a's mechanism is kernels *deleted*: there is no "after" kernel to compare, and nsys's counts
and times prove the deletion. The transposes were pure copies (0 FLOPs), so their cost is just bytes ÷ bandwidth, with
nothing to diagnose. The next question is 4b's: the top 5 after 4a are all memory-bound elementwise or BatchNorm kernels
(`add` 11.4 %, BN backward elemt 10.5 %, ReLU backward 9.7 %, BN backward reduce 8.7 %, BN forward 6.4 %: ~47 %). Each one
reads and writes a whole activation tensor through DRAM, which is exactly what fusion (torch.compile) removes. 4b's
effect is also best measured as per-role time in nsys, because fused kernels replace several kernels at once (no
same-kernel pair for ncu).

## Stage 4b: compile (2026-11-17)

Timed: 428.2 img/s median (cv 0.9 %) vs 4a 413.4 → **step x 1.04**, measurable; ×5.37 vs baseline. Capture
`nsys\20261117-0546`. Not a clean step, because the clocks moved again: memory 7,801 → 7,001 MHz, SM ~1,560 → ~1,770 MHz
(the driver shifted the ~50 W from memory to the SMs; CONCEPTS §5).

| suite (ms) | fwd | bwd | opt | GPU step |
|---|---|---|---|---|
| 4a | 56.9 | 92.3 | 5.8 | 154.9 |
| 4b | 41.4 | 101.8 | 6.4 | 150.9 |
| change | ×0.73 | ×1.10 | ×1.10 | ×0.97 |

**Q: What was the bottleneck in 4a that led to 4b?**
After 4a, the top 5 kernels were all memory-bound elementwise or BatchNorm (`add` 11.4 %, BN backward elemt 10.5 %,
ReLU backward 9.7 %, BN backward reduce 8.7 %, BN forward 6.4 %: ~47 % of GPU time). Each is a separate kernel that
reads a whole activation tensor from DRAM and writes it back. Between two convolutions the forward does conv → BN
apply (read + write) → ReLU (read + write) → in some blocks add (2 reads + write). The data makes several DRAM round
trips for a few FLOPs per element: I ≈ 0.1–0.3 FLOP/B, on the slanted roof (1b ncu: `add` at 91 % DRAM). At the
memory roof, the only lever is fewer bytes (CONCEPTS §6). Precision did its part in 3c; the other part is not writing
intermediates at all.

**Q: What does 4b change?**
`compute.compile = "default"`: `torch.compile(model)` (Inductor). TorchDynamo captures the model as one graph
(`dynamo_unique_graphs` 1, `recompiles_in_window` 0). AOTAutograd derives the backward graph, and Inductor generates
Triton kernels that *fuse* chains of pointwise ops and reductions: BN apply + ReLU (+ add) become one kernel that reads
the conv output once, does the arithmetic in registers, and writes once. That raises intensity (fewer bytes, same
FLOPs) and cuts launches ("fewer, bigger GPU ops"). Convolutions and GEMMs stay cuDNN / cuBLAS calls: Inductor fuses
*around* them, not into them. Costs: `first_step_s` 0.23 → 2.7–5.7 s (with a warm Inductor cache; the first-ever compile
takes much longer), excluded from the timed window; peak memory reserved 3,552 → 3,940 MiB.

**Q: How do I check it in Nsight Systems?**
1. Kernel summary: type `triton` in the name filter. `triton_poi_fused_…` (pointwise) and `triton_red_fused_…`
   (reduction) kernels appear, and their names list what was fused (`triton_red_fused__native_batch_norm_legit_functional…`,
   `triton_poi_fused_add_max_pool2d_with_indices…`). Then type `CUDAFunctor_add`, `threshold_kernel` and
   `batch_norm_`: the eager kernels they replaced should be gone or much rarer.
2. `notes.md`: kernels per step 900 → 780. The profile is now **flat**: the top kernel is 3.1 % (a cuBLAS BF16 GEMM),
   with no single hotspot left. Forward 60.7 → 43.7 ms. cuDNN 55.8 → 57.8 and cuBLAS 20.7 → 25.6 ms: compile doesn't
   touch those calls, and they slowed a little with the memory clock. (*GPU ms per step (projected)* 348.6 → 359.4 is
   the projection artifact from Stage 3a. Ignore it.)
3. Timeline, two-step zoom: in the forward, between consecutive cuDNN/cuBLAS kernels, there's one Triton kernel where
   4a had a chain of BN + ReLU (+ add). On the CUDA API row, Triton launches go through the driver API
   (`cuLaunchKernel`), probably why `notes.md` counts only 146 *runtime* launches per step against 780 kernels.

**Q: Why only 1.04×, when ~47 % of the time was memory-bound?**
A rough ceiling: if fusion halved the bytes of that 47 %, 1 / (0.53 + 0.47 / 2) ≈ 1.3×. The phases show where it went:
- *Forward ×0.73*: fusion worked, −15.5 ms, even at the slower memory clock.
- *Optimizer ×1.10*: it runs outside the compiled model and didn't change, yet it got slower by about the memory-clock
  ratio 7,801 / 7,001 = 1.11. That is the marker that the memory clock cost ~10 % on memory-bound work.
- *Backward ×1.10*: corrected for the memory clock (÷1.11), it lands at ~92 ms, about 4a's 92.3. So compile bought
  roughly nothing in the backward (an estimate). Plausible reasons: BatchNorm backward needs per-channel reductions
  over N·H·W that can't fuse across the cuDNN convolution calls on either side. AOTAutograd's partitioner may also
  recompute cheap pointwise ops in the backward instead of saving them.
So 4b's fusion is real in the forward (~1.1× on the GPU step at equal clocks, an estimate), and the memory-clock drop
took part of it back. A clean comparison needs equal clocks: `nvidia-smi --lock-memory-clocks` if this laptop GPU
allows it (admin, and a deliberate protocol change), otherwise report the split above.

**Q: Do we need ncu for 4b?**
No (GUIDE §6: nsys only). Fused kernels replace *several* eager kernels at once, so there's no same-operation pair for
ncu. The before → after is the role time in nsys (elementwise + BatchNorm ms per step) and the suite's fwd / bwd. And
the profile is flat: the biggest kernel is 3.1 %, so one report explains 3 % of the step. One optional question, if
curious: is a big `triton_red_fused_…batch_norm…` kernel at the DRAM roof? That says whether Inductor's code or the
bytes are the limit, but nothing in the ladder acts on it.
The next stage is visible in the same list: `multi_tensor_apply_kernel … BinaryOpListAlphaFunctor` (2.7 %, the
optimizer's foreach ops, several passes over all parameters) is 4c's target. A fused optimizer does the whole update in
one pass per chunk of parameters, so fewer kernels and fewer bytes.

**Q: In the GUI, 4b's NVTX shows fwd [90.7 ms] but 4a's shows fwd [61.2 ms]. Why is the compiled forward slower?**
It isn't. The two screenshots show two different NVTX rows:
- 4a's `fwd [61.249 ms]` is the NVTX row **under CUDA HW → Default stream 7**, between *Memory* and *cuDNN*. That's the
  **GPU projection**: the GPU time of the forward's kernels. No `bwd` box shows there, because the main thread's `bwd`
  launches only a 1.5 µs kernel (Stage 3a).
- 4b's `fwd [90.700 ms]` / `bwd [60.264 ms]` is the NVTX row **under Threads → python.exe**. That's the **CPU range**:
  how long the main thread took to *issue* the forward.

Like with like, the forward did get faster:

| forward | 4a | 4b |
|---|---|---|
| GPU projection (`notes.md` *forward ms*) | 60.7 | 43.7 |
| suite `fwd_ms_mean` (CUDA events) | 56.9 | 41.4 |

The CPU range is long because of back-pressure (Stage 3a): with no per-step sync, the CPU fills the launch queue and
each launch waits for a free slot. The red *Blocked State* segments inside 4b's CPU `fwd` are those waits. CPU `fwd` of
step N therefore lasts about as long as the GPU takes to drain what's queued ahead of it, mainly step N−1's backward
(suite bwd 101.8 ms). CPU `bwd` (60 ms) is about the GPU forward plus optimizer. Same pattern as 3a: CPU fwd 315–344
≈ GPU bwd 301. Expect 4a's python.exe row to show a CPU `fwd` of roughly 90 ms as well. Only the CPU *step* (153.5 vs
168.5 ms here) tracks the GPU step.

## Stage 4c: fused_opt (2026-11-21)

Timed: 434.6 img/s median (cv 0.1 %) vs 4b 428.2 → step x 1.01, **within run-to-run noise** (|step x − 1| < 2 × 4b's
cv 0.9 %); ×5.45 vs baseline. Memory clock 7,001 MHz in both, SM ~1,770 → ~1,840. Suite `opt_ms_mean` 6.41 → 2.42 ms
(×0.38); fwd 41.4 → 41.8, bwd 101.8 → 103.0 (unchanged); `gpu_step_ms_p50` 150.9 → 147.2. Capture `nsys\20261117-0559`.
`final.toml` = this stage.

**Q: What was the bottleneck in 4b that led to 4c?**
Strictly, none: 4b's profile is flat (top kernel 3.1 %), and the GPU is ~98 % busy with many mid-sized kernels. 4c is
in the ladder because it's cheap, not because it's big. The optimizer was 6.4 ms of a 151 ms GPU step (4.2 %), spent in
`multi_tensor_apply_kernel` launches (`BinaryOpListAlphaFunctor` etc., 2.7 % in 4b's list). Default SGD
(`fused=None`, so the *foreach* path) with momentum 0.9, Nesterov and weight decay makes about five separate passes
over all 25.6 M parameters: weight decay into the gradient, momentum ×0.9, momentum + gradient, the Nesterov
correction, parameter update. Each reads and writes whole FP32 tensors, ~50 B per parameter → ~1.3 GB per step. At
~205 GB/s (7,001 MHz) that's ~6 ms: pure memory traffic, ~0.1 FLOP/B. Ceiling before timing: removing it entirely gives
150.9 / (150.9 − 6.4) ≈ 1.04×.

**Q: What does 4c change?**
`compute.fused_optimizer = true` → `torch.optim.SGD(..., fused=True)` (`hpc/models.py`): one fused kernel per chunk of
parameters reads p, grad and the momentum buffer once and writes p and the buffer once. That's ~20 B per parameter →
~0.5 GB → ~2.5 ms at ~205 GB/s, and the measured value is 2.4. Same maths, ~2.5× fewer bytes and fewer launches
("fewer, bigger GPU ops").

**Q: How do I check it in Nsight Systems?**
1. The **GPU-projected** `opt` range: the NVTX row under *CUDA HW → Default stream 7*, not the python.exe row (see Stage
   4b). `notes.md` *optimizer ms* 6.6 → 2.4.
2. Kernel summary, filter `multi_tensor_apply`. 4b: several foreach functors (`BinaryOpListAlpha…`, scalar mul …) with
   many launches per step. 4c: a fused SGD functor with few launches.
3. Kernels per step 780 → 766, runtime launches per step 146 → 130.
4. Timeline at the step end: a run of short optimizer kernels in 4b, one short block in 4c.
`notes.md`'s cuBLAS 25.6 → 18.7 ms isn't 4c's doing (the optimizer calls no cuBLAS), and the suite's fwd / bwd didn't
move. Library algorithm choice can differ between two profiled processes, so treat per-library ms across captures as
± a few ms.

**Q: Do we need ncu for 4c?**
Not for 4c's own change. The fused kernel is a streaming, memory-bound update, and its time already matches
bytes ÷ bandwidth (2.4 ms vs ~2.5 ms predicted), so there's nothing left to diagnose. The flat profile makes any single
report explain ≤ 3 % of the step. GUIDE §6's "ncu ×3" for `final` is a different job: the whole-ladder "after" set next
to the baseline reports (ncu *Add Baseline*). If done, profile same-role pairs and check FLOPs (Stage 3b/3c: "same
work"). Example: `sm80_xmma_wgrad_implicit_gemm` (now in final's top 5) against the baseline's `wgrad_alg0_engine`,
which is FP32 CUDA cores → BF16 tensor cores for the weight gradient.

**Where the ladder ends:** 4b and 4c are ~1.04× and ~1.01×, the profile is flat, and the GPU is ~98 % busy. That's the
course's "when to stop" (P §10): diminishing returns, no dominant kernel left. Further gains would need a different kind
of change, to the workload (batch size) or the model itself, not another flag.
CUDA graphs would only cut CPU launch cost, and the GPU is already ~98 % busy.

## Run audit (2026-11-21)

**Q: Was there any issue in my stage runs? Do I have to run anything again?**
Checked all 55 `stages` rows on this machine (`query_results --suite stages --config resnet50/`): no pre-flight
failures, every run reached its plateau, and no recompiles in a window. `git_dirty` is True on every row (runs made
with uncommitted files in the tree). That's a reproducibility note, not a data problem: the config hash identifies
the run.

| stage | finding | action |
|---|---|---|
| 1b | repeats 1 and 4 disturbed (41.9 and 32.1 img/s; ~100 s and ~146 s stalls inside the window); cv 52 % | **re-time**: delete the two rows and `runs/stage1b_prefetch-r1-20261114-131503`, `…-r4-20261114-132359`, then `uv run python -m hpc.bench --suite stages --only resnet50/stage1b_prefetch` (~8 min). The median (117.8) and step x hold, but the cv makes 1a → 1b and 1b → 2a read as noise |
| baseline | r4 75.6 img/s with `cpu_pct_mean` 51.8 (others ~40): some other CPU load; cv 2.9 % | optional (within the ~3 % target; would move 1a's step x 1.42 → ~1.41) |
| 3a | cv 3.7 %: r2 ran at 5,471 MHz memory, the others at 7,001 | keep. The driver chose the clock (not interference), so a re-run could flip again. Report the split (Stage 3a) |
| 2a r1, 4b r4 | `cpu_pct_mean` about double the other repeats; img/s −0.6 % and −1.6 % | keep (cv 0.3 % and 0.9 %; medians unaffected) |
| others | cv 0.1–2.2 % | fine |

Not run on this machine (the RTX 4060 has them): `converge`, `final_matrix`, `step1_cold`, `step2_cold`, `cpu_threads`.
They're needed here only if the report compares the two machines on them.

**Done (2026-11-21):** 1b's repeats 1 and 4 re-timed: 118.1 and 117.9 img/s, matching repeats 0, 2 and 3 (117.8–118.0).
1b is now 117.9 img/s, cv 0.1 %, **step x 1.04 over 1a, measurable** (it read "within noise" while cv was 52 %); ×1.48
vs baseline. 2a over 1b: 1.00 (−0.2 %), within noise, as predicted. The *Speedup* lines in `notes.md` of the 1b
captures `nsys\20261114-1332` and `nsys\20261114-1600`, and of 2a's `nsys\20261115-1234`, are updated to match.
