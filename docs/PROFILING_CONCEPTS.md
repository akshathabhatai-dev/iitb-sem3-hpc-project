# Profiling concepts — the course notes, applied to this project

What a profile, a timeline row or a kernel metric *means*, distilled from the course revision notes and mapped onto
this project's captures and stages. The **how** (commands, GUI clicks, screenshots) is in
[GUIDE_resnet50.md](GUIDE_resnet50.md) / [GUIDE_bert.md](GUIDE_bert.md); **timing** is in [RUNBOOK.md](RUNBOOK.md).

How to use this file:
- Explaining a capture, a `notes.md` number or a stage's speedup: start here, cite the source key (e.g. `L5 §8.2`).
- Numbers about *this* machine come from the suites (`tools.query_results`), never from this file. The only numbers
  here are the notes' worked examples and one dated worked example (§10).
- A concept not covered here: open the PDF (below), then add the concept here so the next question finds it.

## Sources

PDFs in `D:\iitb\Sem3- HPC\notes\` (outside the repo). The Read tool cannot page them here (no `pdftoppm`); extract
text instead: `pdftotext -layout "<file>.pdf" "<scratch>/<file>.txt"` (Git Bash ships `pdftotext`), then grep.

| Key | File | What it contributes |
|---|---|---|
| P | `Lec10-13_Profiling_for_Performance_Revision.pdf` | The main source: method, sampling / instrumentation / counters, Amdahl ranking, Nsight Systems, Nsight Compute, occupancy, roofline, when to stop |
| L5 | `Lecture5_HPC_Revision_Notes.pdf` | Timing recipe, arithmetic intensity, roofline moves, the utilisation trap, tool ladder, reading a timeline, **data-loader case study**, symptom → fix playbook, scaling curve |
| L4 | `Lecture4_Revision_Notes.pdf` | Asynchronous GPU and where the timer goes, "95 % utilisation, 8 % of peak", the batch-size puzzle, Amdahl / Karp–Flatt, granularity, stragglers |
| L3 | `Lec-3_Revision_Notes.pdf` | Precision zoo, the BF16 "1.8× not 2×" puzzle, NCHW vs NHWC, warp divergence, padding, coalescing, PCIe vs HBM, the `.item()` trap, DataLoader workers are processes |
| W1 | `HPC_for_AIML_Week1_Revision_Notes.pdf` | Tensor cores, precision formats, FLOP counting (2n³, C ≈ 6PT), training-memory accounting, the three walls, why ML skews memory-bound |
| W3 | `week3_openmp_ml_gpu_notes.pdf` | OpenMP, oversubscription, scheduling, SAXPY "thread count does nothing", tiling |
| L2 | `HPC_Lecture2_Revision.pdf` | Background: memory wall, cache lines, row-major, SIMD/SIMT |
| — | `HPC_Lec14-15_Distributed_Memory_and_MPI.pdf` | Multi-node MPI; not used (one GPU) |

## 1. The method

- **A profiler tells you *what*, never *why* or *what next*** (P §9). The why is a hypothesis you test; the fix is
  yours.
- **The loop** (P §9.1, L5 §2.4): observe → hypothesis → pick the tool that can answer *that* question → test →
  fix one thing → **re-profile** and re-check correctness. Optimisations interact: a win in A can be half-eaten by a
  regression in B, and wall-clock time hides it (P §9.2, "transform/reduce" example).
- **Escalate** (L5 §7.5, "doctor and thermometer"): whole-program timers → coarse counters → timeline / framework
  profiler → one kernel in depth. Each level is more expensive and is entered only on evidence from the one above.
- **GPU order is fixed** (P §18): Nsight Systems first (where: CPU, kernel or transfer?), Nsight Compute only once
  that names one kernel.
- **Start with a question, not a tool** (P §24): read only what answers it.

In this project: the hypothesis is the stage's *Suite should show* row in guide §6; the test is the `stages` suite
(speed) plus a capture (evidence); the re-profile is the `Before -> after` table at the top of each nsys `notes.md`.

## 2. Measuring correctly

| Rule | Source | Here |
|---|---|---|
| GPU work is asynchronous: a timer without synchronisation measures launches, not work. Unsynced time ≈ n·t_launch; synced ≈ max(n·t_launch, t_gpu) + t_sync. Symptoms of a missing sync: time ignores problem size, first iteration huge, FLOP/s above peak | L4 §3.1–3.3 | `StepTimer` uses CUDA events read back after the window (no added syncs) |
| Warm up and discard: the cold call in class was 36.5 ms vs 26 ms warm (1.36×). A cold baseline vs a warm change is a fictitious speedup | L5 §3.2–3.3 | warm-up until `plateaued()` (clock and temperature stable); first step = compile/autotune, excluded |
| Repeat and report a distribution: mean (planning), σ (interference: contention, throttling, uncontrolled I/O), min (intrinsic capability). One number is an anecdote | L5 §3.4 | 5 repeats per stage, median + cv; an odd repeat is itself a finding (e.g. higher `cpu_pct_mean`, `data_wait_ms_p95` = other load) |
| Averages hide tails: read the distribution (P95/P99), not only the mean | P §25.2 | `step_ms_p95` vs `step_ms_p50`: a wide gap = loader hiccups |
| Every profiler perturbs what it measures. Sampling 1–5 %, instrumentation 2–20× (inflates short, hot functions: ρ = 1 + ε/τ̄), hardware counters ≈ 0 but bounded windows, Nsight Compute 20–100× (kernel replay) | P §3–6, §21 | **speed only from suites**; profiles give shares, counts, names. nsys adds ~4–10 % per step at baseline |
| A profile is a function of (source, compiler + flags, input, machine). Fix three, vary one. Profile what you ship (the `-O0` "sprinter with a backpack") and with production-sized inputs | P §7–8 | one toml change per stage; never `--force`; profile the real config after warm-up, full-size batches |

## 3. Ranking targets and setting ceilings

| Formula | Meaning | Source |
|---|---|---|
| S = 1 / (1 − f + f/s) | whole-program speedup when a part with time share f gets s× faster | P §1.2, L5 §17.2 |
| S_max = 1 / (1 − f) | ceiling for that part even at s → ∞ ("chai vs weekend dinners": rank by f first) | P §1.2 |
| t_overlap → max(t1, t2); S ≤ (t1 + t2) / max(t1, t2) ≤ 2 | two stages that can run concurrently (loading ‖ compute) | L5 §8.2 |
| T_pipe = (S_H + S_K + S_D)/n + (n − 1)·M/n → M = max stage | three-stage copy/compute/copy pipeline over n chunks; ceiling 3× | P §20 |
| f = (1/S − 1/P) / (1 − 1/P) (Karp–Flatt) | effective serial fraction from a measured speedup S on P workers; growing with P = overhead | L4 §12.1 |
| E = S / P | parallel efficiency | L4 §9, P §17.1 |
| t(b) = t0 + c·b | step time vs batch: fixed per-step overhead t0 plus per-sample cost c. Doubling b gives > 2× throughput only if c itself fell (tensor cores, better intensity) | L4 §6.2 |

Rules:
- **Compute the ceiling before doing the work** (P §32 V1). A measured speedup above it means something other than
  the intended change moved.
- **The critical path moves** (L5 §8.2): once two stages overlap, only the longer one is worth optimising. Every
  later GPU speed-up shrinks the time the loader can hide behind.
- **Data path before maths** (L5 §8.3): cheaper to change, yields more, and touching the maths risks wrong answers.
- **When to stop** (P §10): deadline, out of ideas, ROI (V·ΔP > C_eng), or roofline proximity (the only
  measurable one).

## 4. Reading an Nsight Systems timeline

**First time in the window.** Time runs left to right on the ruler; every row is one track over time (name, then its
scale). The tree: *CPU (n)* = total CPU load → *GPU → GPU Metrics* = sampled hardware counters (how busy the GPU's
units are) → *Processes → python.exe → CUDA HW* = what the GPU actually ran (kernels, copies) → *Threads* = what each
CPU thread did, with our NVTX boxes. The bottom pane (*Stats System View*) holds whole-capture tables. Hover a box for
its duration; drag across the ruler to measure a span; right-click → *Zoom into Selection*. The idea in one line: the
CPU prepares and queues, the GPU executes; the bottleneck is whichever side the other waits on, so look at what the
CPU does while the GPU is idle. Four passes:
1. *GPU Active* / *SMs Active*: continuous, or blocks with white gaps?
2. In a gap: the main thread's *NVTX* (`load`?) and *CUDA API* (`cudaStreamSynchronize`?) rows.
3. Rule out transfer (*PCIe RX* width, the *Memory* share on CUDA HW) and launch overhead (zoom into a kernel block:
   back to back, or small gaps?).
4. Inside the GPU blocks: the kernel table and *Tensor Active*.

Kernel table: *Time* = share of all GPU kernel time (the sort order); *Total Time* and *Instances* are over the
captured steps (÷ 20 for per step); *Avg / Med / Min / Max* are per call. Name decoder: `wgrad` = conv backward
(weights), `dgrad` = conv backward (input), `scudnn_…` / `sgemm` = FP32 conv / GEMM (`s` = single precision; tensor-core
kernels usually show `tf32`, `bf16`, `16816`, `tensorop` or `xmma` in the name, and *Tensor Active* confirms it),
`bn_fw` / `bn_bw` = BatchNorm, `elementwise…
CUDAFunctor_add` = adds (residuals, gradient sums), `elementwise…BinaryFunctor…threshold_kernel_impl` = ReLU backward,
`elementwise…launch_clamp_scalar` = ReLU forward (`relu` runs as `clamp_min`), `multi_tensor_apply` / `fused` =
optimizer. Divide *Instances* by the steps to match kernels to layers (ResNet-50: 49 ReLUs, 16 residual adds). Ignore as a beginner: Windows *Idle* / *DPC* rows, `torch_cpu`
(the autograd thread queueing backward kernels; *Alert by thread id* = asleep), `libiomp5md` (PyTorch's CPU thread pool;
*User Request* = asleep), *Stream 29*, flat *Memory Usage*, *PCIe Read/Write Requests to BAR*, *Profiler overhead*.

**Procedure** (P §19, L5 §8.1):
1. **Find the dominant bar**: kernel, memory copy or CPU activity?
2. **Look for gaps on the GPU rows.** A gap = the GPU idle while the CPU works. "The gaps, not the busy regions, are
   where the information is"; keep the GPU line contiguous.
3. **Branch**: kernel-bound → name the kernel, go to Nsight Compute; transfer-bound → data movement (pinned memory,
   streams, keep resident); launch-overhead-bound (many tiny kernels, GPU gaps with an idle CPU) → fewer launches,
   fusion, CUDA graphs.

**The statistics view** (P §19.1): *CUDA GPU Kernel Summary* is the GPU's flat profile (sorted by total time = the
priority queue). Its Min/Max columns are a bug detector: a max hundreds of times the mean flags rare slow calls (odd
shape, sync stall, first-call init). But one kernel *name* covers every layer size, so a wide spread can just be shape.

**NVTX** (P §19.2) segments the stream into `step` › `load` / `h2d` / `fwd` / `bwd` / `opt` (`hpc/timing.py`). The
range on the CUDA HW row is the GPU-projected time; on the thread row it is CPU time.

**Symptom → diagnosis → fix** (L5 §9, Table 7), with where it shows here:

| Symptom | Diagnosis | Fix (one at a time) | Seen in this project as | Stages |
|---|---|---|---|---|
| GPU idle, CPU busy | input-bound (host-to-device starvation) | prefetch, more loader workers, pinned memory | white gaps under each `load`; CPU (22) busy in the gaps | ResNet 1a, 1b, 2a, 2b; BERT 2a |
| GPU utilisation fluctuating, loader share high | I/O starvation | more loaders, prefetch, cache, faster storage path | `data_wait_frac`; cold runs (guide §7b) | 1a, 1b, 2b |
| GPU idle *and* CPU idle (waiting) | synchronisation- or launch-overhead-bound | fewer syncs, larger kernels | long `cudaStreamSynchronize` in *CUDA API*; short gaps between kernels | 3a |
| Many tiny kernels on the timeline | launch-overhead-bound | larger batches, fuse | kernels/step in `notes.md`, n·t_launch vs GPU time | 4b, 4c |
| Low FLOP/s with high memory bandwidth | memory-bound (low I) | fuse kernels, locality, keep data resident, lower precision | elementwise / BatchNorm / LayerNorm kernels; ncu SOL memory-high | 3c, 4a, 4b; BERT 4a |
| High FLOP/s near the compute roof | compute-bound | lower / mixed precision, tensor cores, fewer FLOPs | conv / GEMM kernels; ncu SOL compute-high | 3b, 3c |
| 100 % utilisation, low FLOP/s | many small memory-bound kernels | fuse, enlarge; stop trusting utilisation | high *SMs Active* but low `pct_of_measured_peak` | 4b |
| First step far slower | warm-up, not a bottleneck | discard it | compile / autotune step before `profiled` | — |
| Out of memory | capacity-bound | smaller batch, checkpointing, mixed precision, accumulation | `tools.max_batch` | — |

**What the rows mean** (row names and how to open them: guide §4 Step 4):

| Row | Concept |
|---|---|
| *GPU Metrics → SMs Active* | residency of work on the SMs; ~0 in a gap. Busy ≠ productive (§5) |
| *Tensor Active* | tensor cores in use. Flat 0 at FP32 (`fp32_ieee`); should light up from 3b (TF32) and 3c (BF16) (W1 §3.4) |
| *PCIe RX* | host→device copies: one spike per step = the batch. Compare its width with the step: transfer-bound only if it is a big share (L3 §14.1) |
| *DRAM Read/Write Bandwidth* | how hard kernels lean on device memory; high bandwidth + slow = bad access pattern or memory-bound kernel (P §16.1) |
| *GPC / SYS Clock* | dips while the GPU works, recovers in gaps: the laptop's power cap. Why the suite waits for a plateau and why profiled ms ≠ suite ms |
| *CUDA HW → Default stream 7* | everything on one stream = copies cannot overlap compute (FIFO within a stream, P §20) |
| main thread *CUDA API* | `cudaStreamSynchronize` blocks = the CPU waiting for the GPU (`loss.item()`, pageable copies) |
| thread rows, *Blocked State* | running vs blocked. A thread can be "running" while only spin-waiting (§5) |

**When not to open Nsight Compute** (P §19.2): the top kernels are NVIDIA's cuDNN/cuBLAS, already tuned. Unless you
own the kernel, the levers are batching, data loading, transfers, precision and framework-level fusion, which is
exactly what the stage ladder changes. ncu here answers "is this kernel memory- or compute-bound, and did the stage
move it?", not "how do I rewrite it".

## 5. Traps: busy is not working

- **Utilisation = residency, not productivity** (L5 §6.3 "workers entering the hall"; L4 §6.1 "95 % utilisation,
  8 % of peak"; W1 §10.3). Ask for a *rate* (achieved FLOP/s, bandwidth, `pct_of_measured_peak`), not "is it busy".
  Very high utilisation often means many small memory-bound kernels.
- **Spin-waiting looks like full CPU use** (P §13, VTune's "spin time"). Seen here: the main thread stays *running*
  through `cudaStreamSynchronize` (the CUDA driver spin-waits by default), and the `libiomp5md` threads run ~200 ms
  past the end of each `load` (Intel OpenMP spins `KMP_BLOCKTIME`, 200 ms by default, before sleeping). So
  `cpu_pct_mean` overstates real CPU work. Measured by the loader sweep: loading in the training process costs 15× the
  CPU per image of one worker process (PyTorch runs workers with one thread, so they don't spin).
- **Occupancy is a diagnostic, not a target** (P §21.2, Q6): forcing it up by cutting registers spills to local
  memory (DRAM) and can make the kernel slower.
- **Kernel speedup ≠ application speedup** (P §32 V2): Amdahl on the untouched parts, plus transfers and syncs. A
  faster conv shows in the step only by its share of the step.
- **The `.item()` trap** (L3 §14.2): reading a GPU scalar every iteration drains the queue and blocks the CPU; with
  `num_workers = 0` it also stops the CPU from preparing the next batch while the GPU computes.
- **"Halve the bits" ≠ 2×** (L3 §4 "1.8× mystery"): correction machinery (master weights, scaling, higher-precision
  accumulation) and the non-matmul share keep it below 2×.
- **Bandwidth-bound work does not scale with threads** (W3 §17.3, SAXPY flat from 1 to 8 threads): measure intensity
  before tuning parallelism.
- **A second stream is not yet overlap** (P §20: streams only *allow* concurrency). Two ways it silently
  serialises here, both found in ResNet 1b (2026-11-14): (1) `wait_stream(side)` waits for *everything* queued on the
  side stream, so calling it after batch i+1's copy is queued makes batch i wait for that copy too (wait first, then
  queue the next copy: the Apex prefetcher order); (2) the measurement itself: a CUDA timing event recorded right
  after the copy is queued, when the compute stream's last operation was `loss.item()`'s device-to-host copy, queues
  behind the 6 ms upload, and the kernels behind it wait (`StepTimer` now launches a one-element kernel first). How
  to tell: on the timeline the copy and the kernels run at the same time on different rows, with no GPU gap around
  the copy; in `notes.md` GPU busy rises, and nsys's GPU utilisation (which *adds* copy time to kernel time) can exceed
  100 %, only possible with overlap; in the suite, `step_ms_p50` − `gpu_step_ms_p50` ≈ 1 ms (the sync round trip)
  instead of ≈ copy time. The observer can change the observed (P §2): check a timing tool against a run without it.
- **Units**: PCIe in GB/s vs network in Gb/s, a factor of 8 (P §20, L4 §18.1).
- **On a laptop, CPU load slows the GPU.** CPU and GPU share one power budget: the GPU's power limit moves within
  35–50 W and rises when the CPU is idle (L3 §6.1 power budgets). Wasted CPU work (spinning) therefore costs GPU
  clock. Check `power_limit_mean_w` and `sm_clock_median` whenever GPU time changes in a stage that only touched the
  CPU side.

## 6. Nsight Compute: one kernel in depth

- **Why it is slow**: kernel replay, cost ≈ kernels × invocations × passes × t_kernel. One kernel, one metric set,
  one hypothesis; `--launch-skip` / `--launch-count` to pick invocations. `--set full` on everything is the classic
  mistake (P §21).
- **Speed-of-Light first** (P §21.1): compute (SM) % and memory %. At least one should be near 100 %. **Both low =
  latency-bound**: divergence (warp efficiency), uncoalesced access (sectors per request), dependency stalls
  (stall reasons), or too little work (grid too small) (P §22 Q6).
- **Occupancy** (P §21.2) = active warps / max warps per SM. Capped by registers (65 536 per SM: threads ≤ 65 536 / r),
  shared memory, blocks, and the thread limit: 2048 on V100/A100/H100, **1536 (48 warps) on consumer compute
  capability 8.6/8.9 GPUs**, so read the real limit in ncu's *Occupancy* section. GPUs hide DRAM latency (300–400
  cycles) with spare warps, not caches.
- **Guideline targets** (P §21.4; guidelines, not laws): compute > 70 %, memory > 70 %, occupancy > 50 %, warp
  efficiency > 80 %, L2 hit > 80 %. A memory-bound kernel *should* show low compute.

**Roofline** (P §22, L5 §4–5):
- I = FLOPs / bytes moved from DRAM; P_attainable = min(P_peak, B_peak · I); ridge I* = P_peak / B_peak. Left of the
  ridge = memory-bound.
- Intensity is a property of the algorithm (and layout, precision), not the hardware; the hardware supplies the roofs.
- Reference intensities: elementwise add / SAXPY 1/12 FLOP/B (L4 §6.1, W3 §17), `y = a·x` 0.125 (P §21.1), GEMM
  ~N/6, growing with size (L5 §17.3). BatchNorm, ReLU, residual add: low I, memory-bound. Large convolutions and
  GEMMs: high I.
- **What each optimisation does on the roofline** (L5 §5.4):

| Where the kernel sits | What helps | Why |
|---|---|---|
| On the slanted roof (memory-bound) | fuse kernels, improve locality, keep operands resident, lower precision | fewer bytes for the same FLOPs: I rises, the point slides right |
| Below the slanted roof | fix the access pattern (coalescing, stride, blocking) | reaches the bandwidth actually available: the point moves up |
| On / near the flat roof (compute-bound) | tensor cores, lower / mixed precision, fewer redundant FLOPs | raises the roof itself, or lowers the work |
| Below the flat roof, right of the ridge | divergence, occupancy, instruction mix | the units are not being fed |

## 7. Hardware and numeric facts

| Format | Bits (sign / exp / mantissa) | Use | Note |
|---|---|---|---|
| FP32 | 32 (1 / 8 / 23) | baseline training, master weights | on ordinary CUDA cores unless TF32 is allowed |
| TF32 | 19 (1 / 8 / 10) | tensor-core matmul/conv with FP32 range | a drop-in speed-up for FP32 matmuls (W1 §4.2) |
| BF16 | 16 (1 / 8 / 7) | mixed-precision training | FP32 range, less precision; no loss scaling needed |
| FP16 | 16 (1 / 5 / 10) | training / inference | more precision, narrow range: needs loss scaling (L3 §4.2) |

- **Tensor cores** do a small matrix multiply-accumulate tile in one shot, at reduced input precision with
  higher-precision accumulation (W1 §3.4, L3 §12). They prefer dimensions that are multiples of 8 (padding to a
  hardware-friendly boundary, L3 §11).
- **Layout**: NCHW vs NHWC (channels last) decides which accesses are contiguous; match what the conv kernels want
  (L3 §6.3). Contiguous warp accesses coalesce into few transactions (L3 §12.1).
- **PCIe is ~50× narrower than device memory** (tens of GB/s vs TB/s). Golden rule: move data once, keep it
  resident, overlap any transfer with compute (L3 §14). Pinned host memory is what makes copies asynchronous
  (L3 §14.2).
- **DataLoader `num_workers = N` forks N processes**, each with its own memory, results sent back over IPC: more is
  not always faster (L3 §5). Only as many threads/processes as cores run at once (W3 §2.5 oversubscription).
- **FLOP counting** (W1 §5): dot product 2n, matmul 2n³; training ≈ 6 FLOPs per parameter per token (2 forward + 4
  backward), so **backward ≈ 2× forward** is the expected ratio.
- **Training memory** (W1 §6): mixed-precision Adam ≈ 16 bytes per parameter before activations. Activations scale
  with batch × sequence × layers × width.
- **The three walls** (W1 §6.3): compute, memory capacity, I/O (the dataset cannot be read fast enough). The input
  pipeline of a JPEG dataset is an I/O-and-CPU wall in miniature.

## 8. The stage ladder through the notes

What each change is, in course terms, and what a capture should show. Per-stage capture lists and the expected suite
direction: guide §6.

| Stage | Concept (source) | Expected evidence |
|---|---|---|
| ResNet 1a `workers` | the decode is a serial section; parallelise it **one level up**, across images in worker processes, not inside each tiny per-image op (P §11.2 call-count rule; L5 §8.2–8.3; L3 §5). Choose `num_workers` from the supply curve (`tools.mb_loader`) read as a scaling study (efficiency, Karp–Flatt, L4 §9, §12.1; cores, W3 §2.5), but decide by supply against GPU demand: once supply exceeds demand the GPU is the critical path (L5 §8.2) | GPU gaps shrink or vanish; `load` on the main thread becomes a short wait; GPU time per step unchanged. Ceiling = overlap bound (§3) |
| ResNet 1b `prefetch` | pinned memory + a side stream make the copy asynchronous so it overlaps compute (L3 §14.2, P §20); the compute stream waits only for its own batch's copy (§5 "a second stream is not yet overlap") | copies leave stream 7; data-wait ~0; the copy runs under the next step's kernels; the step boundary keeps only the < 1 ms `loss.item()` round trip (GPU busy 98.2 → 99.1 %) |
| ResNet 2a `uint8_gpu` | move fewer bytes (4× smaller batch over PCIe) and move normalisation onto the GPU (L3 §14 golden rule) | H2D size /4; less CPU time per image |
| ResNet 2b `shards` | the I/O wall: a few large sequential reads instead of one file per image, and pre-resized JPEGs (less to decode) (W1 §6.3, L5 §7.3) | warm ≈ same while loading is already hidden behind compute; cold runs much faster (guide §7b) |
| 3a `nosync` (both) | the `.item()` trap removed; the CPU can run ahead like the "waiter at the ticket rail" (L3 §14.2, L4 §3.1). ResNet also turns on `cudnn.benchmark`: cuDNN times every algorithm per convolution shape instead of picking by heuristic | `cudaStreamSynchronize` blocks disappear; the sync alone is a small gain (~1 ms/step) once loading already overlaps. ResNet: the backward conv kernels change (generic `wgrad_alg0`/`dgrad` → GEMM-based) and carry almost all of the measured 1.10x (RTX 4060 laptop, 2026-11-16) |
| 3b `tf32` (both) | tensor cores for FP32-range matmuls and convs (W1 §3.4, L5 §5.4 "specialised circuitry") | *Tensor Active* lights up; conv/GEMM kernel names change; fwd/bwd shrink |
| 3c `bf16` (both) | lower precision raises the compute roof and halves bytes for memory-bound kernels (L5 §5.4); below 2× (L3 "1.8×") and only on the share it touches (Amdahl) | the largest compute gain; elementwise kernels also faster (half the bytes) |
| ResNet 4a `channels_last` | NHWC is the layout the tensor-core conv kernels want; layout transposes disappear (L3 §6.3) | fewer format-conversion kernels; fwd/bwd down |
| BERT 4a `sdpa` | one fused attention kernel instead of several memory-bound ones (L5 §5.4 fusion) | fewer attention kernels; memory traffic down |
| 4b `compile` (both) | kernel fusion of memory-bound elementwise / norm chains (L5 §5.4 "two loops into one"; P §21.1) | kernels/step drop; elementwise share falls; first step much slower (compile = warm-up) |
| 4c `fused_opt` (both) | fewer optimizer kernels. At baseline `opt` is ~1 % of the step: the "chai" (P §1.2); it matters only once everything else has shrunk | `opt` range shrinks |
| BERT 2a `pretokenized` | remove CPU work from the step (tokenise the split once) instead of repeating it every batch, plus 2 workers | CPU gaps shrink |
| BERT 5a `dynamic_pad` (alternative to 5b; both build on 4c) | padding is wasted arithmetic: pad each batch to its longest sequence, rounded up to a multiple of 8 for tensor cores (L3 §11 padding trade) | useful tokens/s up; padded fraction down; up to 16 shapes, so compile falls back to dynamic-shape kernels (recompiles, guide §7) |
| BERT 5b `buckets` (alternative to 5a) | bucketing: length-sorted batches padded to the smallest of 16/32/64/128 (L4 §15 "bucketing") | little padding with only 4 static shapes (compile-friendly) |

## 9. One-line recall

Profilers say what, you say why. Warm up, synchronise, repeat, report a distribution. Rank by time share; compute the
ceiling first; overlap gives at most max(t1, t2). In nsys look at the gaps, then branch: input, transfer, launch or
kernel. Busy is not working. In ncu read SOL first: both low = latency-bound. Memory-bound → fewer bytes or fusion;
compute-bound → tensor cores or lower precision. Re-profile after every change.

## 10. Worked example: ResNet-50 baseline (2026-11-10)

Suite `stages`, 5 repeats (re-query with `uv run python -m tools.query_results --suite stages --config
resnet50/baseline`); capture `results/profiles/baseline/resnet50/nsys/20261110-1126`.

- **Step = 810.9 ms (cv 3.0 %) = data wait 226 ms + GPU 584 ms** (fwd 173, bwd 395, opt 8, h2d 7). The profiled step
  is 843 ms (GPU 623 ms): the profiler adds a few percent, as §2 says.
- **Timeline, §4 procedure.** Dominant bar: kernels, ~620 ms per step. Gaps: one per step, under `load` (205–228 ms,
  PIL decoding in the training process, `num_workers = 0`); load share 26 %. Then ~575 ms of
  `cudaStreamSynchronize` (`loss.item()`): the CPU cannot start the next batch, so loading and compute strictly
  alternate, the "Poor" timeline of L5 Fig. 5(a). Transfer ruled out: 38.5 MB in ~7 ms per step. Launch overhead ruled
  out: 676 kernels × ~15 µs ≈ 10 ms ≪ 584 ms, kernels back to back inside the GPU phase. **Diagnosis: input-bound.**
- **Ceiling for stage 1** (overlap bound): 810.9 / 584 = **1.39×** (~110 img/s). Almost the L5 §8.2 demo (0.859 s
  step, 0.347 s compute), except here the loader is the shorter stage, so overlap can hide it completely.
- **GPU flat profile** (the later stages' targets): convolutions 57 % of GPU time on FP32 CUDA cores (`scudnn`,
  `<float>` kernels; *Tensor Active* flat 0) → 3b, 3c. BatchNorm 20 % and elementwise ~20 % (`CUDAFunctor_add` 8.2 %;
  `BinaryFunctor` 7.1 %, 49 per step = one per ReLU, so ReLU backward), all memory-bound → 3c, 4a, 4b. `opt` ~1 % →
  4c is the chai.
- **Consistency checks**: bwd / fwd = 395 / 173 = 2.3, close to W1's "backward ≈ 2× forward". GPU-side `step` boxes
  619–627 ms (±1 %) vs CPU-side 800–860 ms: the variance lives in the loader, matching the suite (data wait 208–281
  ms). Repeat 4 (data wait 281 ms, `cpu_pct_mean` 51.8 vs ~40 %, normal GPU time) is the "σ = interference" case of
  L5 §3.4. Batch 80 vs 64 gave 119 vs 116 img/s (`baseline.toml`): +3 % for +25 % batch, so the fixed per-step cost t0
  is small (L4 §6.2).
- **Busy ≠ working**: the main thread spins through `cudaStreamSynchronize`, and `libiomp5md` threads run ~200 ms past
  each `load` (§5).
- **py-spy** (`pyspy/20261110-1618`, a CPU sampling profiler, P §3): loading = 28.1 % of the main thread's samples,
  the same 28 % as the suite's data wait. Inside it: decode 47 %, crop+resize 23 %, normalise 12 %, to-float 4 %,
  other 14 %. `loss.item()` = 66 %: the CUDA sync spin again, counted as busy.

- **Loader sweep** (`loader_supply`, 2026-11-10): 0 workers deliver 294 img/s (= the training's data wait) at 53.7 ms
  of CPU per image vs 3.7 ms with one worker process: the thread-pool spin, measured (§5). 8 workers: 1546 img/s
  (files), 4859 (shards), efficiency 71 %; no plateau up to 20 on the hybrid 6 P + 8 E CPU. Kept 8: supply ≥ 10× the
  GPU demand of every stage that inherits it.

- **Stage 1a beat its own ceiling** (1.42× against a predicted ≤ 1.39×): the ceiling assumed constant GPU time, but
  the GPU got 3 % faster. CPU use fell from 43 % to 9 % (no more thread-pool spin), the shared CPU/GPU power budget
  raised the GPU's power limit from 38 to 48 W, and its clock rose 14 %. 1.39 (overlap) × 1.03 (faster GPU) = 1.43 ≈
  measured. Optimisations interact (P §9.2), and a measured gain above a ceiling is a signal to find what else moved.
- **The roofline, seen in two captures**: with the SM clock +14 % and memory bandwidth unchanged, compute-heavy
  convolution kernels got 8–24 % faster (`dgrad` ×0.76, `wgrad` ×0.83) while memory-bound kernels gained only 3–4 %
  (`add`, ReLU backward ×0.97, BatchNorm ×0.96): compute-bound time follows the clock, memory-bound time follows
  bandwidth (P §22).
- **Stage 1a's capture** (`stage1a_workers/…/nsys/20261110-1746`): GPU busy 73 → 95 %, no gaps, the CPU waiting in
  `cudaStreamSynchronize` ~95 % of each step: now kernel-bound. Convolutions 52 % (FP32, tensor pipe idle),
  BatchNorm 21 %, elementwise ~22 %; outside the kernels only the 16 ms pageable H2D copy (~2.5 GB/s of a 10–12 GB/s
  link) and the sync slit.
- **Stage 1b's first timing measured a copy that never overlapped** (`nsys/20261110-1832`): a ~6 ms GPU gap at
  every step boundary, with the copy inside it. Its +3 % came from pinned memory (copy 15.5 → 6.0 ms), not from
  overlap. Two causes (§5 "a second stream is not yet overlap"): the prefetcher waited for the next batch's copy, and
  the suite's timing events, recorded after `loss.item()`, queued behind the upload. Fixed and checked with
  torch.profiler: copy hidden 0 % → 91 %, boundary gap ~8 → ~1.2 ms, step − GPU 6.5 → 1.1 ms. Lesson: an
  optimisation's *mechanism* must be seen in the profile, not inferred from a speedup that matches the ceiling.

The full question-and-answer record of this stage (commands, numbers, decisions): [QA_resnet50.md](QA_resnet50.md).
