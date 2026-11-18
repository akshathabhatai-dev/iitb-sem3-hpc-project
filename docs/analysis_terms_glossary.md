# Analysis Terms Glossary

Every metric, setting and label used in the stage analysis PDFs, ResNet-50 on Food-101, RTX 4060 Laptop. 173 terms. Generated 2026-11-18 by `uv run python -m tools.glossary`. PDF version: `analysis_terms_glossary.pdf`.

**Better when:** *Higher* or *Lower* is better for speed or quality. *Depends*: read with other metrics. *Setting*: a config choice, not a result. *n/a*: a label or definition.

**Two rules apply throughout.** (1) Only the timing suite measures speed; profiles (nsys, ncu) explain it. (2) Utilisation and occupancy describe *how* a kernel runs; elapsed time decides whether it is faster. A high percentage is good only if it is the useful kind of work.

## Contents

- [1. Timing suite: speed and step time](#1-timing-suite-speed-and-step-time)
- [2. GPU and CPU telemetry](#2-gpu-and-cpu-telemetry)
- [3. Input pipeline (data stages 1a–2b)](#3-input-pipeline-data-stages-1a2b)
- [4. Compute settings (stages 3a–4c)](#4-compute-settings-stages-3a4c)
- [5. Nsight Systems (nsys): timeline and summaries](#5-nsight-systems-nsys-timeline-and-summaries)
- [6. Nsight Compute (ncu): per-kernel metrics](#6-nsight-compute-ncu-per-kernel-metrics)
- [7. Kernel name decoder](#7-kernel-name-decoder)
- [8. Bottleneck classes and concepts](#8-bottleneck-classes-and-concepts)
- [9. Accuracy (converge runs)](#9-accuracy-converge-runs)

## 1. Timing suite: speed and step time

From the `stages` suite (5 timed runs per stage). These are the only numbers quoted as speed.

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **Throughput (img/s, samples/s)** | Images (samples) trained per second | Training speed over the 60 s timed window | Higher | The headline number. Median of 5 runs. Baseline 63.8 → 3b 157.0 img/s. |
| **Median of 5** | Middle value of the 5 repeats | Typical run, robust to one outlier | n/a | Used instead of the mean so one disturbed run cannot move the result. |
| **Min–max whiskers** | Lowest and highest of the 5 runs | Spread of the runs | Narrower | 1a: 90–109 img/s (wide); 3b: 156.7–158.3 (narrow). |
| **Step time** | Time per training step (one batch of 64) | Wall-clock ms between step starts | Lower | Throughput = 64 / step time. 3b: 408 ms. |
| **p50 / p95 / p5** | 50th / 95th / 5th percentile | Typical / slow-tail / fast-tail step time | Lower | p95 far above p50 means occasional slow steps (stalls). Baseline 1002 / 1088 ms. |
| **GPU step p50** | GPU step time from CUDA events, 50th percentile | Time the GPU spends per step | Lower | If close to the wall-clock step, the GPU is the limit. 3b: 406 vs 408 ms. |
| **Step x** | Speedup over the previous stage (the parent config) | Throughput ratio this stage / parent | Higher | Measures one optimisation in isolation. 3b: x1.21 over 3a. |
| **vs baseline** | Cumulative speedup over the baseline config | Throughput ratio this stage / baseline | Higher | 3b: x2.46. |
| **Measurable / noise** | analysis.tables significance flag | Whether the step x exceeds run-to-run noise | Measurable | A step x within twice the larger CV of the two stages is flagged noise (2a, 2b). |
| **CV (run-to-run)** | Coefficient of Variation = std / mean across the 5 runs | Repeatability of the stage | Lower | Below ~1 % is a stable measurement. 1a 7.2 % (copy jitter), 2b 0.1 %. |
| **Within-run step CV** | CV of step times inside one run | Step-to-step jitter | Lower | Rose to ~10 % at 3a/3b because without the sync the CPU issues steps in bursts; throughput is not noisier. |
| **Data wait** | Time the training loop waits for the next batch | Input-pipeline stall per step | Lower | Baseline 466 ms (46 % of the step) → ~0.5 ms from 1a on. |
| **Data-wait share (data_wait_frac)** | Data wait / step time | Fraction of the step spent starving | Lower | Above a few % means input-bound. |
| **H2D copy (on compute stream)** | Host-to-Device copy of the batch | ms the copy blocks the compute stream | Lower | 1a: 97 ms (pageable, serialised); 1b on: ~0 (moved to a side stream). |
| **Forward (fwd)** | Forward pass | ms computing the model's output and loss | Lower | 3b: 142 ms. |
| **Backward (bwd)** | Backward pass (back-propagation) | ms computing gradients | Lower | About 2x forward. 3a and 3b gains were mostly here: 378 → 328 → 260 ms. |
| **Optimizer (opt)** | Optimizer step (SGD update) | ms updating weights | Lower | ~6 ms (1.4 %): why 4c is expected to be small. |
| **Other** | Step time minus all measured phases | Unaccounted overhead (Python, launches) | Lower | 1a: 13 ms. |
| **GPU span (busy share of window)** | Fraction of the timed window with GPU work queued | How continuously the GPU is fed | Higher | Baseline 54 % → 99.8 % (1a–2b) → 99.99 % (3a). |
| **Achieved TFLOPS** | Tera (10^12) FLoating-point OPerations per Second | Model FLOPs per step / GPU step time | Higher | 3b: 3.82 TFLOPS. FLOPs are counted once per step (eagerly), so it measures useful work. |
| **% of measured peak (pct_of_measured_peak)** | Achieved TFLOPS / measured peak for the active precision | How close the step is to the GPU's math limit | Higher | Peaks from mb_roofline: FP32 5.88, TF32 11.5, BF16 23.9 TFLOPS. 3a 54 % of FP32, 3b 33 % of TF32. |
| **FLOPs per step** | Floating-point operations in one training step | Arithmetic work per batch | Fixed | Constant for a model and batch; only precision/algorithm changes how fast it is done. |
| **GPU-only ceiling (replay)** | Throughput with one real batch reused on the GPU (configs/resnet50/step1/s0_replay_gpu.toml) | Max speed with zero input cost, at given compute settings | Reference | 117.1 img/s for FP32. A stage at the ceiling is GPU-bound (1b–2b). |
| **Warm-up / plateau** | Steps run before timing until SM clock and temperature stop changing | Time to a steady state | Lower | Timing starts only after the plateau so clocks are comparable. 3b: ~50 s. |
| **First step** | Time of step 1 | Compile / autotune / allocation cost | Lower | cudnn.benchmark autotunes here; torch.compile will compile here. Excluded from timing. |
| **Timed window** | The 60 s measured after warm-up | Duration over which metrics are averaged | n/a | Same for every run. |
| **Repeat (r0–r4)** | One fresh process per run | Independent sample | n/a | Rounds are interleaved across configs with GPU cooldown between. |
| **Warm cache / cold cache** | Dataset files already in OS RAM vs read from disk | Effect of disk I/O | n/a | Cold = RAMMap empties the Windows standby list before each run. No I/O wall found on this machine. |
| **Pre-flight** | hpc.env.preflight checks before a run | AC power, clocks, temperature, no other GPU load | Passed | A run with --force (skipped pre-flight) is never valid data. |
| **config_hash** | SHA-1 of the resolved config (minus meta) | Identity of a run | n/a | hpc.bench skips (config_hash, repeat) already in the CSV; changing any key re-runs. |

## 2. GPU and CPU telemetry

NVML samples during the timed window, and process CPU accounting.

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **SM clock (median)** | Streaming Multiprocessor clock frequency | GPU core speed in MHz | Higher | Drops as load rises under the power cap: 2055 MHz (baseline, half idle) → ~1680 (1b–2b) → 1740 (3b). |
| **Memory clock** | VRAM clock | DRAM speed | Stable | Constant in suite runs; ncu captures can differ (6.99 vs 7.99 GHz). |
| **Power (mean)** | Board power draw in watts | Energy use | Depends | At the 50 W cap from 1b on: speed must then come from doing work in fewer cycles. |
| **Power limit / cap** | Max board power allowed (50 W) | The laptop's power budget | n/a | The real ceiling of this GPU. |
| **Power-capped / throttled share** | Fraction of samples where the GPU was limited by power (or thermals) | How often the clock is held back | Lower | 100 % from 1b on. Thermal throttling would show as thermal_frac. |
| **Temperature (max)** | Peak GPU temperature °C | Thermal state | Lower | ~71–75 °C; day-dependent, not attributed to stages. |
| **GPU util (NVML)** | % of time at least one kernel ran | Coarse busy indicator | Higher | Busy ≠ productive: say nothing about how well the kernel uses the SMs. |
| **CPU core-ms per image** | CPU time (trainer + all workers) / images trained | CPU cost of feeding one image | Lower | 159.5 (baseline) → 2.0 (3a/3b). 3a's drop: no spin-wait in cudaStreamSynchronize. |
| **Whole-machine CPU %** | Average CPU utilisation of all cores | Total CPU load incl. background | Lower | Includes other processes; not attributed. |
| **Peak VRAM reserved / allocated** | Max GPU memory held by PyTorch's caching allocator / actually used by tensors | Memory footprint | Lower | Limits batch size (8 GB card). 3b: 6638 MiB reserved. |
| **Disk read MB/s** | Average disk read rate | I/O demand | n/a | ~3–6 MB/s needed; NVMe gives GB/s. |

## 3. Input pipeline (data stages 1a–2b)

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **num_workers** | DataLoader worker processes | Parallel JPEG decoders | Setting | 0 (baseline: decode on the training thread) → 8 (1a). |
| **persistent_workers** | Keep workers alive across epochs | Avoids re-spawn cost | Setting | Saves ~24 s per epoch on Windows. |
| **pin_memory / pinned (page-locked) memory** | Host memory the OS cannot page out | Allows async DMA copies | Setting | Needed for copy/compute overlap. Pageable copies are staged by the CPU through a driver buffer. |
| **Pageable memory** | Ordinary host memory | Copy needs a CPU staging step | Avoid | 1a's 97 ms copy. |
| **DMA** | Direct Memory Access | Copy engine moves data without the CPU | n/a | Async Copy Engine rows in nsys. |
| **prefetch_factor** | Batches queued per worker | Loader buffer depth | Setting | 4 × 8 workers = 32 batches in flight. |
| **Prefetcher (stream) / side stream** | StreamPrefetcher: copies batch i+1 on a second CUDA stream | Overlap of copy with compute | Setting | 1b. Copy hidden behind the forward pass. |
| **CUDA stream** | An ordered queue of GPU work | Work in one stream runs in order; different streams can overlap | n/a | Default stream 7 = compute; the prefetcher uses its own. |
| **transfer: float_cpu / uint8_gpu** | Where uint8 → float conversion and normalisation happen | Bytes sent over PCIe | Setting | uint8_gpu (2a) ships 1 byte per pixel instead of 4: 38.5 → 9.6 MB per step. |
| **H2D bytes per step** | Host-to-Device bytes per batch | PCIe traffic | Lower | 9.6 MB from 2a. |
| **PCIe bandwidth** | Peripheral Component Interconnect Express transfer rate | CPU↔GPU link speed | Higher | Measured ~12.6 GB/s pinned, ~10.5 pageable (theoretical 15.75). |
| **source: files / shards** | Per-file JPEGs vs WebDataset tar shards | How images are read | Setting | 2b: 76 tar shards of 256 px pre-resized JPEGs (fewer, sequential reads, cheaper decode). |
| **WebDataset shard** | A .tar file holding many samples | Sequential-read data format | n/a | Avoids opening thousands of small files. |
| **Loader supply** | Images/s the DataLoader delivers with no GPU work (mb_loader) | Input pipeline capacity | Higher | 8 workers: 1222 (files float) / 2103 (uint8) / 4608 (shards). Must exceed GPU demand. |
| **GPU demand** | Images/s the GPU consumes at a stage | What the loader must supply | n/a | 157 img/s at 3b; ~450 expected at the end of the ladder. |
| **Headroom** | Supply / demand | Margin before input becomes the bottleneck | Higher | 29x at 3b. |
| **Decode cost (machine_decode)** | CPU ms per image per pipeline step, one core | Where CPU time goes in the loader | Lower | JPEG decode dominates. |
| **Amdahl parallel fraction** | Share of work that scales with threads (mb_cpu_threads) | Limit of CPU parallel speed-up | Higher | 0.67 → max ~3x. |

## 4. Compute settings (stages 3a–4c)

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **sync_every_step / loss.item()** | Copy the loss to the CPU after every step | Forces the CPU to wait for the GPU | false | 3a removes it: the CPU can queue work ahead; no ~1 ms gap per step. |
| **cudnn.benchmark / autotuning** | cuDNN times every algorithm per convolution shape and keeps the fastest | Algorithm choice | true (fixed shapes) | 3a: generic wgrad_alg0/dgrad replaced, backward −49 ms. |
| **precision: fp32_ieee** | IEEE-754 single precision (32-bit, 23-bit mantissa) | Full-precision math on CUDA cores | Reference | Baseline–3a. |
| **TF32** | TensorFloat-32: FP32 range, 10-bit mantissa, on Tensor Cores | Matmul/conv inputs rounded; FP32 storage and accumulation | Setting | 3b: x1.21, no accuracy loss here. |
| **BF16** | Brain Floating Point 16 (8-bit exponent, 7-bit mantissa) | Half the bytes, 2x Tensor Core peak | Setting | 3c via autocast; same range as FP32, so no loss scaling needed. |
| **FP16** | IEEE half precision (5-bit exponent, 10-bit mantissa) | Half the bytes; narrow range | Setting | Needs a grad scaler. |
| **Autocast / AMP** | Automatic Mixed Precision | Runs safe ops in lower precision, keeps sensitive ops in FP32 | Setting | Used for BF16/FP16. |
| **Grad scaler** | Gradient loss scaling | Prevents FP16 gradient underflow | Setting | Only for FP16. |
| **Mantissa** | Fraction bits of a float | Precision (significant digits) | More = more precise | FP32 23, TF32 10, BF16 7 bits. |
| **channels_last / NHWC vs NCHW** | Memory layout: batch, Height, Width, Channels vs batch, Channels, H, W | Order of tensor elements in memory | NHWC for Tensor Cores | 4a. 3b's profile shows 22 ms/step of cuDNN NCHW↔NHWC transposes that NHWC removes. |
| **torch.compile / Inductor** | PyTorch graph compiler generating fused Triton kernels | Fewer, fused kernels | Setting | 4b: targets 226 elementwise launches per step. |
| **Kernel fusion** | Merging several ops into one kernel | Fewer passes over memory and launches | More fusion | Main fix for memory-bound elementwise work. |
| **Fused optimizer / foreach** | One kernel (fused) or batched launches (foreach) for the SGD update | Optimizer launch count | Setting | 4c. |
| **Recompiles / dynamo graphs** | torch.compile re-compilations, unique graphs | Compile instability | Lower | Should be 0 in the timed window. |

## 5. Nsight Systems (nsys): timeline and summaries

Whole-program timeline of CPU threads, CUDA API calls, GPU kernels and copies. Profiled runs are quoted only as shares and counts, never as speed.

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **NVTX range** | NVIDIA Tools Extension marker | Named time span: profiled, step, load, h2d, fwd, bwd, opt | n/a | Thread row = CPU time; CUDA HW row = projected GPU time (hpc/timing.py). |
| **Projected GPU time** | GPU work launched inside an NVTX range | GPU ms attributed to a phase | n/a | Not meaningful from 3a on: with no sync, ranges overlap earlier steps' kernels (1,009 ms 'steps'). |
| **Load share** | CPU time in 'load' / step time | Share of step spent getting the batch | Lower | Baseline 33 % → 0 %. |
| **GPU busy %** | Kernel time / profiled time | How full the GPU timeline is | Higher | 66 % → 99.4 %. |
| **GPU utilisation (nsys analyze)** | nsys 'gpu_time_util' rule | Same idea, computed by nsys | Higher | 99.7 % at 3a/3b. |
| **GPU idle gaps ≥ 100 ms** | Count of long periods with no GPU work | Starvation events | Lower | 19 (baseline) → 0. |
| **cudaStreamSynchronize per step** | CUDA API call that blocks the CPU until the stream finishes | Host–device syncs | Lower | 3 (baseline) → 1 (1b) → 0 (3a). |
| **Kernels per step** | GPU kernel executions per step | Granularity of GPU work | Lower (fewer, bigger) | ~711 at 3b; compile should cut it. |
| **Kernel launches per step / CPU µs each** | cudaLaunchKernel calls and their CPU cost | Launch overhead | Lower | 579 launches, ~488 µs each at 3b (blocked by a full queue). |
| **Launch overhead** | CPU time to submit a kernel | Fixed cost per kernel | Lower | Matters when many tiny kernels run: fix with fusion or CUDA graphs. |
| **Queue wait (launch → start)** | Delay between a kernel's launch and its start on the GPU | How far the CPU runs ahead | Higher = GPU never starves | 692 ms at 3b: the CPU is ~1.5 steps ahead. |
| **CUDA API row** | Host-side CUDA calls on a thread | What the CPU asks the driver to do | n/a | Green blocks = cudaStreamSynchronize. |
| **CUDA HW / [All Streams] / Default stream** | Device-side timeline | Kernels and memcpys as executed | n/a | '99.6 % Kernels' = share of GPU time in kernels. |
| **Memcpy HtoD** | Memory copy Host to Device | Batch transfer on the timeline | Short, overlapped | On Async Copy Engine from 1b. |
| **Async / Sync Copy Engine Active** | DMA engine busy % | Copy activity | n/a | Copy Engine 1 blip per step = the batch upload. |
| **GPU Metrics [10 kHz]** | Hardware counters sampled 10,000 times per second | Rows below | n/a | Coarse, over time; ncu gives per-kernel detail. |
| **GPC / SYS clock frequency** | Graphics Processing Cluster / system clock | Clock over time | Higher | Dips under load = power cap. |
| **GPU Active** | Any engine busy | Whether the GPU is doing anything | Higher | Solid from 1b. |
| **Compute in Flight** | Compute work resident on the GPU | Kernel occupancy of the timeline | Higher | Solid from 1b. |
| **SMs Active** | Share of SMs with at least one warp | Spatial use of the 24 SMs | Higher | Busy ≠ productive. |
| **SM Instructions / SM Issue** | Instruction throughput / issue-slot use | How hard SMs execute | Higher | Expand SM Instructions to find Tensor Active. |
| **Tensor Active** | Tensor Core pipe busy % | Whether Tensor Cores are used | Higher for conv/GEMM | Flat 0 at FP32 (baseline–3a); lights up at 3b. A sub-row of SM Instructions. |
| **SM Warp Occupancy** | Resident warps per SM over time | Latency-hiding capacity | Depends | See occupancy (ncu). |
| **DRAM Bandwidth** | VRAM read/write rate over time | Memory traffic | Depends | High during BatchNorm/elementwise. |
| **PCIe RX / TX Throughput** | Receive (host→GPU) / transmit over PCIe | Link traffic | Small share | One spike per step = the batch. |
| **cuDNN / cuBLAS rows** | NVIDIA deep-learning / BLAS library call ranges | Library time per step | n/a | capture.ps1 buckets kernels by these ranges (convolutions, BatchNorm, GEMMs). |
| **CUDA GPU Kernel Summary** | nsys stats table cuda_gpu_kern_sum | Per-kernel totals | n/a | The GPU's flat profile, sorted by Time %. |
| **Time %** | Kernel's share of total GPU kernel time | Priority for optimisation | n/a | Top rows = where to look first. |
| **Total Time / Instances** | Sum of durations / number of calls in the capture | Cost and frequency | n/a | Divide by 20 profiled steps for per-step values. |
| **Avg / Med / Min / Max / StdDev** | Per-call statistics | Spread of one kernel name | n/a | Wide spread = different layer shapes, or rare stalls. |

## 6. Nsight Compute (ncu): per-kernel metrics

One kernel launch replayed many times with the SM clock locked at 1.62 GHz. Percentages are vs that kernel's own peak; cycles are comparable across captures, times are not the real run's.

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **SOL** | Speed Of Light | Achieved throughput as % of hardware peak, per unit | Higher | First section of every ncu report. |
| **SM % (Compute (SM) Throughput)** | Streaming Multiprocessor throughput | Busiest compute sub-unit, % of peak | Higher | If SM % > Mem %, the kernel leans compute-bound. |
| **Mem % (Memory Throughput)** | Busiest memory unit (L1, L2, DRAM, shared), % of peak | Memory pressure | Higher | ≥ 80 % = that memory unit is the limit. |
| **DRAM %** | Dynamic RAM (VRAM) throughput, % of peak (~234 GB/s) | Off-chip bandwidth use | Depends | 80–94 % on BatchNorm/elementwise = memory-bound; low on a GEMM = good cache reuse. |
| **L1/TEX, L2 cache throughput** | Level-1 (per-SM, texture) and Level-2 (shared) cache throughput | Cache traffic | Depends | Which level carries the data. |
| **FMA %** | Fused Multiply-Add pipe utilisation | FP32 CUDA-core math | Higher for FP32 math | 40–53 % on baseline/3a convolutions. |
| **ALU** | Arithmetic Logic Unit pipe | Integer/logic ops | n/a | Address math, comparisons. |
| **LSU** | Load/Store Unit pipe | Memory instructions issued | n/a | Busiest physical pipe on the TF32 GEMM (28 %). |
| **Tensor % (Tensor (All) / Tensor (FP))** | Tensor Core pipe utilisation | Tensor Core math | Higher for conv/GEMM | 0 at FP32; 44.6 % on 3b's top GEMM. |
| **Pipe Utilization** | Compute Workload Analysis chart | Per-pipe busy % (elapsed cycles) | n/a | Shows which unit does the work. |
| **Registers per thread** | On-chip registers each thread uses | Per-thread fast storage | Trade-off | More registers → fewer resident threads. wgrad_alg0 118, alg1 66, TF32 GEMM 216. |
| **Shared memory per block (static / dynamic)** | Programmer-managed on-chip memory per thread block | Tile storage | Trade-off | TF32 GEMM: 82 KB → 1 block per SM. |
| **Theoretical occupancy** | Max resident warps / hardware max (48 per SM) | Upper bound set by registers, shared memory, block size | Enough, not max | Limits shown as Block Limit Registers / Shared Mem / Warps. |
| **Achieved occupancy** | Average resident warps actually measured | Real latency-hiding capacity | Enough, not max | Big gap to theoretical = imbalance or tail. 8 % still gives 89 % of TF32 peak on a big-tile GEMM. |
| **Warp** | Group of 32 threads executing together | Unit of scheduling | n/a | 4 schedulers per SM, max 12 warps each. |
| **Block / grid size** | Threads per block / number of blocks | Launch shape | n/a | Grid (16,1,64) = 1024 blocks. |
| **Waves per SM** | Blocks / (SMs × blocks per SM) | How many rounds of blocks run | Many, or whole numbers | 1.78 waves = last wave leaves SMs idle (tail effect). |
| **L1 hit % / L2 hit %** | Share of requests served by that cache | Data reuse | Higher | conv1 70 %, BatchNorm 23 %. |
| **Elapsed cycles** | Kernel duration in clock cycles at 1.62 GHz | Speed of this launch | Lower | The speed metric. Compare only same-layer launches (e.g. conv1 4.92 M vs 5.06 M). |
| **Duration** | Elapsed cycles / clock | Kernel time at the locked clock | Lower | Not the real run's time. |
| **SM / DRAM frequency** | Clock during the capture | Lock check | Equal across captures | 1.62 GHz SM; DRAM 7.99 (one capture 6.99). |
| **Executed IPC** | Instructions Per Cycle | Instructions completed per cycle per SM | Higher | 0.59 on the TF32 GEMM: few, but very large, MMA instructions. |
| **Issue slots busy** | Share of cycles a scheduler issued an instruction | Scheduler use | Higher | Low + low throughput = latency-bound. |
| **Mem busy / Max bandwidth** | Busiest memory pipeline / highest bandwidth unit | Memory subsystem load | Depends | Max bandwidth = the most-used memory unit; equals Mem % in the SOL table. Near 80 %+ = memory is the limit. |
| **Uncoalesced access / excessive sectors** | Memory requests that fetch 32-byte sectors only partly used | Wasted memory traffic | Lower | 'Only 7 of 32 bytes used', '75 % of sectors wasted' (splitK_interior). |
| **CPI stall / scoreboard dependency** | Cycles Per Instruction stall reason: waiting for a memory result | Why warps wait | Lower | L1TEX stall = memory latency. |
| **Estimated speedup** | ncu rule's guess of local gain if fixed | Priority of a warning | n/a | An upper bound, not a promise (55 % on the 89 %-of-peak GEMM). |
| **Latency Issue / High Throughput / Balanced** | ncu SOL verdict | Bottleneck class | n/a | Latency issue = both compute and memory  80 %. |
| **Roofline** | Performance vs arithmetic intensity chart | Whether a kernel is compute- or memory-bound | Near a roof | Flat roof = peak FLOP/s; sloped roof = bandwidth × intensity. |
| **Arithmetic intensity (AI)** | FLOPs / bytes moved (FLOP/byte) | Work per byte | Higher (more reuse) | BatchNorm ~1, convolutions ~50–200. |
| **Ridge point** | Intensity where memory and compute roofs meet | Boundary between memory- and compute-bound | n/a | FP32 ~25, TF32 ~49, BF16 ~102 FLOP/byte (mb_roofline). |
| **% of peak (roofline)** | Achieved FLOP/s / theoretical peak at the locked clock | Distance from the roof | Higher | Different denominator from the suite's measured peak. TF32 GEMM: 89 %. |
| **Tensor Core roofline ops/cycle** | Tensor operations per cycle per precision row | Which precision the Tensor Cores ran | Higher | Only Src:tf32 Dst:fp32 non-zero at 3b: 5,475 of 6,144. |
| **Locked clock** | ncu fixes SM clock for repeatable counters | Comparability | n/a | Why ncu times ≠ suite times. |
| **Stem (capture.bat -Kernels)** | Name substring used to pick a kernel | Which launch is profiled | n/a | First launch whose name matches: check grid size to confirm the layer. |

## 7. Kernel name decoder

Reading the kernel names in nsys and ncu tables.

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **scudnn / sgemm** | cuDNN / cuBLAS single-precision (s = FP32) kernels | FP32 convolution / matrix multiply | n/a | CUDA cores, no Tensor Cores. |
| **fprop / dgrad / wgrad** | Forward propagation / data gradient / weight gradient | Which part of a convolution | n/a | dgrad and wgrad are the backward pass. |
| **wgrad_alg0 / alg1, dgrad_engine** | cuDNN generic direct-convolution gradient algorithms | Heuristic choices before 3a | n/a | Replaced by autotuning. |
| **implicit GEMM** | Convolution computed as a matrix multiply without materialising it | Algorithm family | n/a | Most Tensor Core convolutions. |
| **splitK** | Split the reduction (K) dimension across blocks, then add | Parallelism for small outputs | n/a | splitKreduce = the final add. |
| **Winograd** | Fast convolution transform for 3×3 filters | Fewer multiplies | n/a | FP32 only here. |
| **tensorop / xmma / s1688 / 16816** | Tensor Core MMA instruction kernels (shape 16×8×8 / 16×8×16) | Tensor Core kernels | n/a | Present from 3b. |
| **tf32f32_tf32f32_f32** | Input and output types (TF32 in, FP32 accumulate) | Precision of the kernel | n/a | Confirms TF32 math with FP32 accumulation, as the 3b config sets. |
| **nn / nt / tn** | Transpose flags of the two GEMM operands | Memory layout of A and B | n/a | _nn was DRAM-bound, _nt near the roof. |
| **align4 / alignc4** | Operand alignment to 4 elements | Kernel requirement | n/a | Why conv1 (3 input channels) cannot use it (inference). |
| **256x64_16x4** | Thread-block tile 256×64, K-step 16, 4 pipeline stages | Tile size | n/a | Big tile → high reuse, low occupancy. |
| **nchwToNhwc / nhwcToNchw** | Layout transpose kernels | Overhead of NCHW tensors | Lower | 22 ms/step at 3b; removed by channels_last. |
| **bn_fw / bn_bw (1C11)** | BatchNorm forward / backward | Normalisation kernels | n/a | Memory-bound (DRAM 80–94 %). |
| **vectorized_elementwise_kernel** | One-op-per-element kernel, 4 elements per thread | ReLU, adds, scaling | n/a | Memory-bound; fused by torch.compile. |
| **CUDAFunctor_add / threshold / clamp** | Add (residuals, grads) / ReLU backward / ReLU forward | Specific elementwise ops | n/a | 33 + 49 + 49 launches per step. |
| **DivFunctor / sub** | Input normalisation (x − mean) / std | Stage 2a's on-GPU normalise | n/a | On the prefetcher's side stream. |
| **multi_tensor_apply** | Batched (foreach) optimizer kernel | SGD update | n/a | Fused by 4c. |

## 8. Bottleneck classes and concepts

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **Input-bound** | GPU waits for data | Data wait / idle gaps | Avoid | Baseline. Fix: workers, prefetch, pinned memory. |
| **Transfer-bound** | GPU waits for H2D copies | Copy share of step | Avoid | 1a. Fix: pinned + side-stream overlap, fewer bytes. |
| **GPU-bound** | GPU fully busy; speed set by kernels | GPU busy ~100 % | Expected end state | 1b on. Further gains must change the kernels. |
| **Compute-bound** | Kernel limited by math units | High SM/FMA/Tensor %, right of ridge | n/a | Fix: Tensor Cores, lower precision, better algorithm. |
| **Memory-bound** | Kernel limited by bandwidth | High DRAM %, left of ridge | n/a | Fix: fewer bytes (BF16), fusion, layout. |
| **Latency-bound** | Neither unit busy; warps wait | Both SM % and Mem % low | n/a | Fix: more parallel work, occupancy, bigger grids. |
| **Launch-overhead-bound** | Many tiny kernels; GPU gaps with idle CPU | Kernels per step vs GPU time | n/a | Fix: fusion, CUDA graphs, compile. |
| **Sync-bound** | CPU and GPU wait for each other | cudaStreamSynchronize, step-boundary gaps | n/a | Fix: remove per-step syncs (3a). |
| **Amdahl's law** | Speedup ≤ 1 / ((1 − p) + p / s) | Limit from speeding up only a fraction p by s | n/a | TF32 doubling 59 % of 3a's time caps the gain at 1.42x. |
| **Tail effect** | Last partial wave of blocks leaves SMs idle | Fractional waves | n/a | wgrad_alg1 at 1.78 waves: the second wave fills only 78 % of the SMs. |
| **Coalescing** | Neighbouring threads reading neighbouring addresses | Memory efficiency | Coalesced | Uncoalesced = wasted sectors. |
| **Power cap effect** | Fixed watts: more work per cycle → lower clock | Clock vs load | n/a | Why speed comes from fewer cycles, not more power. |

## 9. Accuracy (converge runs)

| Term | Full form | What it measures | Better when | Short explanation / example |
|---|---|---|---|---|
| **Epoch** | One pass over the training set | Training progress | n/a | 5 epochs per stage. |
| **Train loss** | Average training loss (cross-entropy, label smoothing) | Fit to training data | Lower | ~2.0 after 5 epochs. |
| **val_acc (subset5000)** | Validation accuracy on a fixed 5,000-image subset | Generalisation per epoch | Higher | Cheap per-epoch check. |
| **Full test accuracy** | Accuracy on the full Food-101 test set (25,250 images) | Final quality | Higher | Baseline 76.70 %, 3b 75.33 %. |
| **Time to accuracy** | Training time to reach a given accuracy | Real end-to-end benefit | Lower | 88 → 41 min for 5 epochs. |
| **Seed** | Random seed | Reproducibility | n/a | One seed per stage: differences < ~0.5 pp are within noise. |
