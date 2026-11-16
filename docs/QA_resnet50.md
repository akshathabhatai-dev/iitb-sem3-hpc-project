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
