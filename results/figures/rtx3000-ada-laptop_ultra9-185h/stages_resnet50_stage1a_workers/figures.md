# Figures: Baseline vs 1a

- machine: `rtx3000-ada-laptop_ultra9-185h`, suite `stages`; target `resnet50/stage1a_workers`, previous `resnet50/baseline`
- command: `uv run python -m analysis.stage_figures resnet50/stage1a_workers`
- colours: Baseline `#2a78d6`, 1a `#eb6834`

## 01_throughput.png

Median throughput per stage, min-max whiskers; label = median and speedup over the baseline. Dashed: FP32 GPU-only ceiling 118.7 (ceilings.json).

| stage | images/s | min-max | step x | vs baseline | run CV |
|---|---|---|---|---|---|
| Baseline | 79.7 | 75.6-81.0 | - | 1.00x | 2.9% |
| 1a workers | 113.3 | 110.9-113.4 | 1.42x | 1.42x | 1.0% |

## 02_step_breakdown.png

Mean step time split into phases (median over runs of each run's per-phase mean; Other = mean step minus the phases).

| ms per step | Baseline | 1a workers |
|---|---|---|
| Step p50 (wall clock) | 802.1 | 564.8 |
| GPU step p50 | 579.0 | 564.1 |
| Data wait | 212.1 | 0.6 |
| H2D copy on compute stream | 7.0 | 15.5 |
| Forward | 172.7 | 168.7 |
| Backward | 390.3 | 364.4 |
| Optimizer | 8.3 | 8.3 |
| Other | 12.9 | 7.2 |

## 03_phase_delta.png

Phase times from the timed suite, Baseline vs 1a workers: Data wait 212.1 -> 0.6 ms (-211.6), H2D copy on compute stream 7.0 -> 15.5 ms (+8.5), Forward 172.7 -> 168.7 ms (-4.0), Backward 390.3 -> 364.4 ms (-25.8), Optimizer 8.3 -> 8.3 ms (+0.0). Right: GPU time per profiled step in cuDNN/cuBLAS ranges (nsys_nvtx_gpu_proj_sum.csv, captures 20261110-1126 and 20261110-1746): cuDNN convolutions 354.4 -> 295.5 ms, cuDNN BatchNorm 122.2 -> 117.9 ms, cuBLAS GEMMs 21.0 -> 17.1 ms.

## 04_h2d_copy.png

Host-to-device copies per profiled step (nsys_cuda_gpu_mem_size_sum / _time_sum, latest capture per stage). Hatched = side-stream prefetcher, the copy overlaps compute: Baseline 38.5 MB in 6.3 ms (20261110-1126), 1a 38.5 MB in 15.5 ms (20261110-1746).

## 05_profile_counters.png

From each stage's latest nsys capture (20 profiled steps; shares and counts only): GPU busy = kernel time / profiled time; cudaStreamSynchronize calls per step; kernel launches per step. Baseline 72.6 % / 3 / 676, 1a 95.2 % / 3 / 676.

## 06_cpu.png

Left: CPU time of the trainer and its workers over the timed window / samples trained. Right: CPU utilisation of the whole machine. Baseline 107.2 core-ms, 41 %, 1a workers 13.0 core-ms, 9 %.

## 07_gpu_power_clock.png

Mean board power (dashed: limit), median SM clock and share of telemetry samples with the GPU power-capped, timed window: Baseline 30.9 W / 1620 MHz / 69 %, 1a 47.1 W / 1785 MHz / 71 %.

## 08_per_repeat.png

Each repeat in run order, stages Baseline, 1a. Right: Data wait (the phase that changed most from Baseline to 1a).

## 09_runs_vs_clock.png

Each timed run's throughput against its median SM clock: a stage whose points rise with the clock is GPU-bound; Baseline 1365-1680 MHz, 1a 1710-1800 MHz.

## 11_loader_supply.png

Loader-only supply against workers (loader_supply.csv). Dashed: expected demand at the end of the ladder: ~450 images/s; GPU demand at 1a (FP32): 113 images/s. At 8 workers: baseline 1536 images/s.

## 12_decode_cost.png

Per-image CPU cost of each input-pipeline step, one core, full-size JPEGs (machine_decode.csv).

## 13_stability.png

Every timed run of Baseline, 1a workers; CV = std/mean over the suite's runs: Baseline 2.9%, 1a 1.0%.

## 14_variance.png

Each timed run's samples/s as % from its stage's median (stages suite); CV = std/mean: Baseline 2.9%, 1a 1.0%. analysis.tables flags a step x within twice the larger CV as noise.

## 16_latency.png

Wall-clock time per training step (stages suite, median over runs of each run's p50 / p95), and each stage as a point of latency against throughput. Every stage trains the same batch, so lower step latency is higher throughput; ms per sample = step p50 / batch.

| stage | batch | step p50 ms | step p95 ms | ms per image | images/s |
|---|---|---|---|---|---|
| Baseline | 64 | 802.1 | 848.4 | 12.53 | 79.7 |
| 1a workers | 64 | 564.8 | 568.0 | 8.82 | 113.3 |

## 17_batch_scaling.png

tools.max_batch rows (resnet50, FP32, channels_last=False, git no-commit; median per batch of 1 sweeps): one synthetic batch resident on the GPU, so no input pipeline and no clock plateau protocol; a scaling shape, not a suite speed. Diamond: 1a in the timed suite at batch 64, wall p50 564.8 ms (GPU step p50 564.1 ms), 113.3 images/s. batch 8: 72.4 ms, 111/s, batch 16: 135.6 ms, 118/s, batch 32: 282.0 ms, 113/s, batch 64: 537.3 ms, 119/s, batch 80: 690.4 ms, 116/s.

## 18_cost.png

Cost of training per stage. Energy = mean GPU board power (NVML, timed window) / samples per second; GPU only: CPU, RAM and the rest of the laptop are not metered. An epoch is the resnet50 training split, 75,750 images, at the median suite throughput (no evaluation, no first-step compile). 

| stage | power W | images/s | J per image | x less energy vs Baseline | min per epoch | Wh per epoch |
|---|---|---|---|---|---|---|
| Baseline | 30.9 | 79.7 | 0.388 | 1.00x | 15.8 | 8.2 |
| 1a workers | 47.1 | 113.3 | 0.415 | 0.93x | 11.1 | 8.7 |

## 19_amdahl.png

Amdahl's law per change, from the per-phase step times of figure 02 (Other included, so the phases add up to the mean step): p = share of the previous stage's step in the phases that got faster by more than 1% of that step (smaller moves are noise), s = how much faster they got, prediction 1/((1-p)+p/s), limit 1/(1-p) = those phases costing nothing. Measured = ratio of median samples/s. Measured below the prediction = phases that got slower (last column, ms per step) or wall-clock vs CUDA-event differences. Left: "max" is printed only below 10x; a larger limit means p is near 1 (the change sped up almost the whole step), which is no reachable ceiling (see the table). Right: the target's change as a curve over s; dashed: if only 1a's GPU compute (forward + backward + optimizer, p = 0.959) got faster, the whole step could gain at most 24.3x.

| change | phases that got faster | p | s | predicted | measured | limit | slower phases ms |
|---|---|---|---|---|---|---|---|
| Baseline → 1a | Data wait, Backward | 0.750 | 1.65x | 1.420x | 1.422x | 4.00x | +8.5 |
