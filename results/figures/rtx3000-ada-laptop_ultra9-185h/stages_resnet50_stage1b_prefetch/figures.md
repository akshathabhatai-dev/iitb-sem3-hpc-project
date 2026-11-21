# Figures: Baseline vs 1a vs 1b

- machine: `rtx3000-ada-laptop_ultra9-185h`, suite `stages`; target `resnet50/stage1b_prefetch`, previous `resnet50/stage1a_workers`
- command: `uv run python -m analysis.stage_figures resnet50/stage1b_prefetch`
- colours: Baseline `#2a78d6`, 1a `#eb6834`, 1b `#1baf7a`

## 01_throughput.png

Median throughput per stage, min-max whiskers; label = median and speedup over the baseline. Dashed: FP32 GPU-only ceiling 118.7 (ceilings.json).

| stage | images/s | min-max | step x | vs baseline | run CV |
|---|---|---|---|---|---|
| Baseline | 79.7 | 75.6-81.0 | - | 1.00x | 2.9% |
| 1a workers | 113.3 | 110.9-113.4 | 1.42x | 1.42x | 1.0% |
| 1b prefetch | 117.9 | 117.8-118.1 | 1.04x | 1.48x | 0.1% |

## 02_step_breakdown.png

Mean step time split into phases (median over runs of each run's per-phase mean; Other = mean step minus the phases).

| ms per step | Baseline | 1a workers | 1b prefetch |
|---|---|---|---|
| Step p50 (wall clock) | 802.1 | 564.8 | 542.7 |
| GPU step p50 | 579.0 | 564.1 | 541.9 |
| Data wait | 212.1 | 0.6 | 0.6 |
| H2D copy on compute stream | 7.0 | 15.5 | 0.0 |
| Forward | 172.7 | 168.7 | 168.9 |
| Backward | 390.3 | 364.4 | 364.0 |
| Optimizer | 8.3 | 8.3 | 8.3 |
| Other | 12.9 | 7.2 | 1.0 |

## 03_phase_delta.png

Phase times from the timed suite, 1a workers vs 1b prefetch: H2D copy on compute stream 15.5 -> 0.0 ms (-15.4), Forward 168.7 -> 168.9 ms (+0.1), Backward 364.4 -> 364.0 ms (-0.4), Optimizer 8.3 -> 8.3 ms (+0.0). Right: GPU time per profiled step in cuDNN/cuBLAS ranges (nsys_nvtx_gpu_proj_sum.csv, captures 20261110-1746 and 20261114-1600): cuDNN convolutions 295.5 -> 300.0 ms, cuDNN BatchNorm 117.9 -> 121.8 ms, cuBLAS GEMMs 17.1 -> 17.4 ms.

## 04_h2d_copy.png

Host-to-device copies per profiled step (nsys_cuda_gpu_mem_size_sum / _time_sum, latest capture per stage). Hatched = side-stream prefetcher, the copy overlaps compute: Baseline 38.5 MB in 6.3 ms (20261110-1126), 1a 38.5 MB in 15.5 ms (20261110-1746), 1b 38.5 MB in 6.0 ms (20261114-1600).

## 05_profile_counters.png

From each stage's latest nsys capture (20 profiled steps; shares and counts only): GPU busy = kernel time / profiled time; cudaStreamSynchronize calls per step; kernel launches per step. Baseline 72.6 % / 3 / 676, 1a 95.2 % / 3 / 676, 1b 99.1 % / 1 / 676.

## 06_cpu.png

Left: CPU time of the trainer and its workers over the timed window / samples trained. Right: CPU utilisation of the whole machine. Baseline 107.2 core-ms, 41 %, 1a workers 13.0 core-ms, 9 %, 1b prefetch 13.9 core-ms, 11 %.

## 07_gpu_power_clock.png

Mean board power (dashed: limit), median SM clock and share of telemetry samples with the GPU power-capped, timed window: Baseline 30.9 W / 1620 MHz / 69 %, 1a 47.1 W / 1785 MHz / 71 %, 1b 48.5 W / 1815 MHz / 70 %.

## 08_per_repeat.png

Each repeat in run order, stages Baseline, 1a, 1b. Right: H2D copy on compute stream (the phase that changed most from 1a to 1b).

## 09_runs_vs_clock.png

Each timed run's throughput against its median SM clock: a stage whose points rise with the clock is GPU-bound; Baseline 1365-1680 MHz, 1a 1710-1800 MHz, 1b 1770-1815 MHz.

## 11_loader_supply.png

Loader-only supply against workers (loader_supply.csv). Dashed: expected demand at the end of the ladder: ~450 images/s; GPU demand at 1b (FP32): 118 images/s. At 8 workers: baseline 1536 images/s.

## 12_decode_cost.png

Per-image CPU cost of each input-pipeline step, one core, full-size JPEGs (machine_decode.csv).

## 13_stability.png

Every timed run of Baseline, 1a workers, 1b prefetch; CV = std/mean over the suite's runs: Baseline 2.9%, 1a 1.0%, 1b 0.1%.

## 14_variance.png

Each timed run's samples/s as % from its stage's median (stages suite); CV = std/mean: Baseline 2.9%, 1a 1.0%, 1b 0.1%. analysis.tables flags a step x within twice the larger CV as noise.

## 16_latency.png

Wall-clock time per training step (stages suite, median over runs of each run's p50 / p95), and each stage as a point of latency against throughput. Every stage trains the same batch, so lower step latency is higher throughput; ms per sample = step p50 / batch.

| stage | batch | step p50 ms | step p95 ms | ms per image | images/s |
|---|---|---|---|---|---|
| Baseline | 64 | 802.1 | 848.4 | 12.53 | 79.7 |
| 1a workers | 64 | 564.8 | 568.0 | 8.82 | 113.3 |
| 1b prefetch | 64 | 542.7 | 545.6 | 8.48 | 117.9 |

## 17_batch_scaling.png

tools.max_batch rows (resnet50, FP32, channels_last=False, git no-commit; median per batch of 1 sweeps): one synthetic batch resident on the GPU, so no input pipeline and no clock plateau protocol; a scaling shape, not a suite speed. Diamond: 1b in the timed suite at batch 64, wall p50 542.7 ms (GPU step p50 541.9 ms), 117.9 images/s. batch 8: 72.4 ms, 111/s, batch 16: 135.6 ms, 118/s, batch 32: 282.0 ms, 113/s, batch 64: 537.3 ms, 119/s, batch 80: 690.4 ms, 116/s.

## 18_cost.png

Cost of training per stage. Energy = mean GPU board power (NVML, timed window) / samples per second; GPU only: CPU, RAM and the rest of the laptop are not metered. An epoch is the resnet50 training split, 75,750 images, at the median suite throughput (no evaluation, no first-step compile). 

| stage | power W | images/s | J per image | x less energy vs Baseline | min per epoch | Wh per epoch |
|---|---|---|---|---|---|---|
| Baseline | 30.9 | 79.7 | 0.388 | 1.00x | 15.8 | 8.2 |
| 1a workers | 47.1 | 113.3 | 0.415 | 0.93x | 11.1 | 8.7 |
| 1b prefetch | 48.5 | 117.9 | 0.412 | 0.94x | 10.7 | 8.7 |

## 19_amdahl.png

Amdahl's law per change, from the per-phase step times of figure 02 (Other included, so the phases add up to the mean step): p = share of the previous stage's step in the phases that got faster by more than 1% of that step (smaller moves are noise), s = how much faster they got, prediction 1/((1-p)+p/s), limit 1/(1-p) = those phases costing nothing. Measured = ratio of median samples/s. Measured below the prediction = phases that got slower (last column, ms per step) or wall-clock vs CUDA-event differences. Left: "max" is printed only below 10x; a larger limit means p is near 1 (the change sped up almost the whole step), which is no reachable ceiling (see the table). Right: the target's change as a curve over s; dashed: if only 1b's GPU compute (forward + backward + optimizer, p = 0.997) got faster, the whole step could gain at most 330.5x.

| change | phases that got faster | p | s | predicted | measured | limit | slower phases ms |
|---|---|---|---|---|---|---|---|
| Baseline → 1a | Data wait, Backward | 0.750 | 1.65x | 1.420x | 1.422x | 4.00x | +8.5 |
| 1a → 1b | H2D copy on compute stream, Other | 0.040 | 22.07x | 1.040x | 1.040x | 1.04x | +0.0 |
