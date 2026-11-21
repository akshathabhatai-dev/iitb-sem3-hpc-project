# Figures: Baseline vs 1a vs 1b vs 2a vs 2b vs 3a vs 3b vs 3c vs 4a vs 4b vs 4c

- machine: `rtx3000-ada-laptop_ultra9-185h`, suite `stages`; target `resnet50/stage4c_fused_opt`, previous `resnet50/stage4b_compile`
- command: `uv run python -m analysis.stage_figures resnet50/stage4c_fused_opt`
- colours: Baseline `#2a78d6`, 1a `#eb6834`, 1b `#1baf7a`, 2a `#6250d6`, 2b `#eda100`, 3a `#e87ba4`, 3b `#008300`, 3c `#e34948`, 4a `#0f9ba8`, 4b `#9a6a2f`, 4c `#5b6b7c`

## 01_throughput.png

Median throughput per stage, min-max whiskers; label = median and speedup over the baseline. Dashed: FP32 GPU-only ceiling 118.7 (ceilings.json).

| stage | images/s | min-max | step x | vs baseline | run CV |
|---|---|---|---|---|---|
| Baseline | 79.7 | 75.6-81.0 | - | 1.00x | 2.9% |
| 1a workers | 113.3 | 110.9-113.4 | 1.42x | 1.42x | 1.0% |
| 1b prefetch | 117.9 | 117.8-118.1 | 1.04x | 1.48x | 0.1% |
| 2a uint8 GPU | 117.6 | 116.9-117.8 | 1.00x | 1.48x | 0.3% |
| 2b shards | 117.5 | 117.4-117.8 | 1.00x | 1.47x | 0.1% |
| 3a no sync + cudnn.benchmark | 142.1 | 131.4-144.5 | 1.21x | 1.78x | 3.7% |
| 3b TF32 | 179.0 | 178.7-188.2 | 1.26x | 2.25x | 2.2% |
| 3c BF16 | 338.9 | 336.4-341.5 | 1.89x | 4.25x | 0.6% |
| 4a channels_last | 413.4 | 410.9-413.7 | 1.22x | 5.19x | 0.3% |
| 4b torch.compile | 428.2 | 421.1-432.2 | 1.04x | 5.37x | 0.9% |
| 4c fused optimizer | 434.6 | 434.2-435.3 | 1.01x | 5.45x | 0.1% |

## 02_step_breakdown.png

Mean step time split into phases (median over runs of each run's per-phase mean; Other = mean step minus the phases).

| ms per step | Baseline | 1a workers | 1b prefetch | 2a uint8 GPU | 2b shards | 3a no sync + cudnn.benchmark | 3b TF32 | 3c BF16 | 4a channels_last | 4b torch.compile | 4c fused optimizer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Step p50 (wall clock) | 802.1 | 564.8 | 542.7 | 543.7 | 544.6 | 448.7 | 349.9 | 188.5 | 153.4 | 152.2 | 144.0 |
| GPU step p50 | 579.0 | 564.1 | 541.9 | 542.9 | 543.7 | 448.0 | 346.4 | 188.0 | 154.8 | 150.9 | 147.3 |
| Data wait | 212.1 | 0.6 | 0.6 | 0.8 | 0.7 | 0.5 | 0.4 | 0.5 | 0.5 | 0.5 | 0.5 |
| H2D copy on compute stream | 7.0 | 15.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Forward | 172.7 | 168.7 | 168.9 | 170.0 | 170.1 | 146.8 | 120.1 | 67.0 | 56.9 | 41.4 | 41.8 |
| Backward | 390.3 | 364.4 | 364.0 | 364.1 | 364.8 | 296.9 | 231.0 | 116.0 | 92.1 | 101.6 | 103.0 |
| Optimizer | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | 6.6 | 6.0 | 6.3 | 5.8 | 6.4 | 2.4 |
| Other | 12.9 | 7.2 | 1.0 | 0.9 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 03_phase_delta.png

Phase times from the timed suite, 4b torch.compile vs 4c fused optimizer: Forward 41.4 -> 41.8 ms (+0.3), Backward 101.6 -> 103.0 ms (+1.4), Optimizer 6.4 -> 2.4 ms (-4.0). Right: GPU time per profiled step in cuDNN/cuBLAS ranges (nsys_nvtx_gpu_proj_sum.csv, captures 20261117-0546 and 20261117-0559): cuDNN convolutions 57.8 -> 58.7 ms, cuBLAS GEMMs 25.6 -> 18.7 ms.

## 04_h2d_copy.png

Host-to-device copies per profiled step (nsys_cuda_gpu_mem_size_sum / _time_sum, latest capture per stage). Hatched = side-stream prefetcher, the copy overlaps compute: Baseline 38.5 MB in 6.3 ms (20261110-1126), 1a 38.5 MB in 15.5 ms (20261110-1746), 1b 38.5 MB in 6.0 ms (20261114-1600), 2a 9.6 MB in 1.5 ms (20261115-1234), 3a 9.6 MB in 1.0 ms (20261115-1321), 3b 9.6 MB in 1.0 ms (20261115-1742), 3c 9.6 MB in 0.8 ms (20261115-1809), 4a 9.6 MB in 0.8 ms (20261115-1858), 4b 9.6 MB in 0.8 ms (20261117-0546), 4c 9.6 MB in 0.8 ms (20261117-0559). No capture: 2b.

## 05_profile_counters.png

From each stage's latest nsys capture (20 profiled steps; shares and counts only): GPU busy = kernel time / profiled time; cudaStreamSynchronize calls per step; kernel launches per step. Baseline 72.6 % / 3 / 676, 1a 95.2 % / 3 / 676, 1b 99.1 % / 1 / 676, 2a 99.3 % / 1 / 679, 3a 99.5 % / 0 / 717, 3b 99.3 % / 0 / 733, 3c 98.3 % / 0 / 959, 4a 98.1 % / 0 / 900, 4b 97.9 % / 0 / 780, 4c 97.8 % / 0 / 766.

## 06_cpu.png

Left: CPU time of the trainer and its workers over the timed window / samples trained. Right: CPU utilisation of the whole machine. Baseline 107.2 core-ms, 41 %, 1a workers 13.0 core-ms, 9 %, 1b prefetch 13.9 core-ms, 11 %, 2a uint8 GPU 11.4 core-ms, 11 %, 2b shards 10.2 core-ms, 10 %, 3a no sync + cudnn.benchmark 1.9 core-ms, 4 %, 3b TF32 1.9 core-ms, 5 %, 3c BF16 2.4 core-ms, 9 %, 4a channels_last 2.1 core-ms, 8 %, 4b torch.compile 2.0 core-ms, 8 %, 4c fused optimizer 2.0 core-ms, 8 %.

## 07_gpu_power_clock.png

Mean board power (dashed: limit), median SM clock and share of telemetry samples with the GPU power-capped, timed window: Baseline 30.9 W / 1620 MHz / 69 %, 1a 47.1 W / 1785 MHz / 71 %, 1b 48.5 W / 1815 MHz / 70 %, 2a 48.3 W / 1800 MHz / 69 %, 2b 48.2 W / 1770 MHz / 71 %, 3a 49.5 W / 1605 MHz / 99 %, 3b 46.4 W / 1470 MHz / 65 %, 3c 49.6 W / 1545 MHz / 100 %, 4a 49.9 W / 1560 MHz / 100 %, 4b 49.6 W / 1770 MHz / 91 %, 4c 49.8 W / 1830 MHz / 92 %.

## 08_per_repeat.png

Each repeat in run order, stages 3c, 4a, 4b, 4c. Right: Optimizer (the phase that changed most from 4b to 4c).

## 09_runs_vs_clock.png

Each timed run's throughput against its median SM clock: a stage whose points rise with the clock is GPU-bound; 3c 1545-1560 MHz, 4a 1545-1575 MHz, 4b 1725-1800 MHz, 4c 1830-1860 MHz.

## 11_loader_supply.png

Loader-only supply against workers (loader_supply.csv). Dashed: expected demand at the end of the ladder: ~450 images/s; GPU demand at 4c (BF16): 435 images/s. At 8 workers: baseline 1536, stage2a_uint8_gpu 2424, stage2b_shards 4817 images/s.

## 12_decode_cost.png

Per-image CPU cost of each input-pipeline step, one core, full-size JPEGs (machine_decode.csv).

## 13_stability.png

Every timed run of 3c BF16, 4a channels_last, 4b torch.compile, 4c fused optimizer; CV = std/mean over the suite's runs: 3c 0.6%, 4a 0.3%, 4b 0.9%, 4c 0.1%.

## 14_variance.png

Each timed run's samples/s as % from its stage's median (stages suite); CV = std/mean: Baseline 2.9%, 1a 1.0%, 1b 0.1%, 2a 0.3%, 2b 0.1%, 3a 3.7%, 3b 2.2%, 3c 0.6%, 4a 0.3%, 4b 0.9%, 4c 0.1%. analysis.tables flags a step x within twice the larger CV as noise.

## 16_latency.png

Wall-clock time per training step (stages suite, median over runs of each run's p50 / p95), and each stage as a point of latency against throughput. Every stage trains the same batch, so lower step latency is higher throughput; ms per sample = step p50 / batch.

| stage | batch | step p50 ms | step p95 ms | ms per image | images/s |
|---|---|---|---|---|---|
| Baseline | 64 | 802.1 | 848.4 | 12.53 | 79.7 |
| 1a workers | 64 | 564.8 | 568.0 | 8.82 | 113.3 |
| 1b prefetch | 64 | 542.7 | 545.6 | 8.48 | 117.9 |
| 2a uint8 GPU | 64 | 543.7 | 546.8 | 8.50 | 117.6 |
| 2b shards | 64 | 544.6 | 546.9 | 8.51 | 117.5 |
| 3a no sync + cudnn.benchmark | 64 | 448.7 | 504.6 | 7.01 | 142.1 |
| 3b TF32 | 64 | 349.9 | 404.1 | 5.47 | 179.0 |
| 3c BF16 | 64 | 188.5 | 198.0 | 2.94 | 338.9 |
| 4a channels_last | 64 | 153.4 | 162.9 | 2.40 | 413.4 |
| 4b torch.compile | 64 | 152.2 | 154.1 | 2.38 | 428.2 |
| 4c fused optimizer | 64 | 144.0 | 153.6 | 2.25 | 434.6 |

## 18_cost.png

Cost of training per stage. Energy = mean GPU board power (NVML, timed window) / samples per second; GPU only: CPU, RAM and the rest of the laptop are not metered. An epoch is the resnet50 training split, 75,750 images, at the median suite throughput (no evaluation, no first-step compile). 

| stage | power W | images/s | J per image | x less energy vs Baseline | min per epoch | Wh per epoch |
|---|---|---|---|---|---|---|
| Baseline | 30.9 | 79.7 | 0.388 | 1.00x | 15.8 | 8.2 |
| 1a workers | 47.1 | 113.3 | 0.415 | 0.93x | 11.1 | 8.7 |
| 1b prefetch | 48.5 | 117.9 | 0.412 | 0.94x | 10.7 | 8.7 |
| 2a uint8 GPU | 48.3 | 117.6 | 0.411 | 0.94x | 10.7 | 8.6 |
| 2b shards | 48.2 | 117.5 | 0.410 | 0.95x | 10.7 | 8.6 |
| 3a no sync + cudnn.benchmark | 49.5 | 142.1 | 0.348 | 1.12x | 8.9 | 7.3 |
| 3b TF32 | 46.4 | 179.0 | 0.259 | 1.50x | 7.1 | 5.5 |
| 3c BF16 | 49.6 | 338.9 | 0.146 | 2.65x | 3.7 | 3.1 |
| 4a channels_last | 49.9 | 413.4 | 0.121 | 3.21x | 3.1 | 2.5 |
| 4b torch.compile | 49.6 | 428.2 | 0.116 | 3.35x | 2.9 | 2.4 |
| 4c fused optimizer | 49.8 | 434.6 | 0.115 | 3.39x | 2.9 | 2.4 |

## 19_amdahl.png

Amdahl's law per change, from the per-phase step times of figure 02 (Other included, so the phases add up to the mean step): p = share of the previous stage's step in the phases that got faster by more than 1% of that step (smaller moves are noise), s = how much faster they got, prediction 1/((1-p)+p/s), limit 1/(1-p) = those phases costing nothing. Measured = ratio of median samples/s. Measured below the prediction = phases that got slower (last column, ms per step) or wall-clock vs CUDA-event differences. Left: "max" is printed only below 10x; a larger limit means p is near 1 (the change sped up almost the whole step), which is no reachable ceiling (see the table). Right: the target's change as a curve over s; dashed: if only 4c's GPU compute (forward + backward + optimizer, p = 0.996) got faster, the whole step could gain at most 283.8x.

| change | phases that got faster | p | s | predicted | measured | limit | slower phases ms |
|---|---|---|---|---|---|---|---|
| Baseline → 1a | Data wait, Backward | 0.750 | 1.65x | 1.420x | 1.422x | 4.00x | +8.5 |
| 1a → 1b | H2D copy on compute stream, Other | 0.040 | 22.07x | 1.040x | 1.040x | 1.04x | +0.0 |
| 1b → 2a | - | 0.000 | 1.00x | 1.000x | 0.998x | 1.00x | +0.0 |
| 2a → 2b | - | 0.000 | 1.00x | 1.000x | 0.999x | 1.00x | +0.0 |
| 2b → 3a | Forward, Backward | 0.982 | 1.21x | 1.201x | 1.210x | 54.91x | +0.0 |
| 3a → 3b | Forward, Backward | 0.984 | 1.26x | 1.258x | 1.259x | 63.48x | +0.0 |
| 3b → 3c | Forward, Backward | 0.982 | 1.92x | 1.887x | 1.894x | 55.51x | +0.0 |
| 3c → 4a | Forward, Backward | 0.964 | 1.23x | 1.218x | 1.220x | 27.62x | +0.0 |
| 4a → 4b | Forward | 0.366 | 1.37x | 1.110x | 1.036x | 1.58x | +9.5 |
| 4b → 4c | Optimizer | 0.043 | 2.65x | 1.027x | 1.015x | 1.04x | +0.0 |
