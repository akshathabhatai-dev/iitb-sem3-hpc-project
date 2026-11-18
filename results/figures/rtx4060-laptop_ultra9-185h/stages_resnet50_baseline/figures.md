# Figures: Baseline

- machine: `rtx4060-laptop_ultra9-185h`, suite `stages`; target `resnet50/baseline`, previous `None`
- command: `uv run python -m analysis.stage_figures resnet50/baseline`
- colours: Baseline `#2a78d6`

## 01_throughput.png

Median throughput per stage, min-max whiskers; label = median and speedup over the baseline. Dashed: FP32 GPU-only ceiling 117.1 (ceilings.json).

| stage | images/s | min-max | step x | vs baseline | run CV |
|---|---|---|---|---|---|
| Baseline | 63.8 | 62.0-67.3 | - | 1.00x | 3.3% |

## 02_step_breakdown.png

Mean step time split into phases (median over runs of each run's per-phase mean; Other = mean step minus the phases).

| ms per step | Baseline |
|---|---|
| Step p50 (wall clock) | 1002.4 |
| GPU step p50 | 535.2 |
| Data wait | 466.1 |
| H2D copy on compute stream | 5.5 |
| Forward | 153.1 |
| Backward | 371.7 |
| Optimizer | 6.3 |
| Other | 0.3 |

## 04_h2d_copy.png

Host-to-device copies per profiled step (nsys_cuda_gpu_mem_size_sum / _time_sum, latest capture per stage). Hatched = side-stream prefetcher, the copy overlaps compute: Baseline 38.5 MB in 4.1 ms (20261027-2228).

## 05_profile_counters.png

From each stage's latest nsys capture (20 profiled steps; shares and counts only): GPU busy = kernel time / profiled time; cudaStreamSynchronize calls per step; kernel launches per step. Baseline 65.8 % / 3 / 676.

## 06_cpu.png

Left: CPU time of the trainer and its workers over the timed window / samples trained. Right: CPU utilisation of the whole machine. Baseline 159.5 core-ms, 58 %.

## 07_gpu_power_clock.png

Mean board power (dashed: limit), median SM clock and share of telemetry samples with the GPU power-capped, timed window: Baseline 35.4 W / 2055 MHz / 56 %.

## 08_per_repeat.png

Each repeat in run order, stages Baseline. Right: Backward (the phase that changed most from - to Baseline).

## 09_runs_vs_clock.png

Each timed run's throughput against its median SM clock: a stage whose points rise with the clock is GPU-bound; Baseline 1935-2085 MHz.

## 10_cold_cache.png

Warm (solid, stages suite) vs cold cache (hatched; step1_cold, RAMMap standby list emptied before each repeat): Baseline warm 63.8 (5 runs, data-wait 46.5 %); Baseline cold 71.2 (12 runs, data-wait 40.3 %).

## 11_loader_supply.png

Loader-only supply against workers (loader_supply.csv). Dashed: expected demand at the end of the ladder: ~450 images/s; GPU demand at Baseline (FP32): 64 images/s. At 0 workers: baseline 229 images/s.

## 12_decode_cost.png

Per-image CPU cost of each input-pipeline step, one core, full-size JPEGs (machine_decode.csv).

## 13_stability.png

Every timed run of Baseline; CV = std/mean over the suite's runs: Baseline 3.3%. Squares: 12 cold-cache runs.

## 14_variance.png

Each timed run's samples/s as % from its stage's median (stages suite); CV = std/mean: Baseline 3.3%. analysis.tables flags a step x within twice the larger CV as noise.

## 15_time_to_accuracy.png

Accuracy on the fixed eval subset after each epoch against cumulative training time (converge.csv); star = full test set at the end. Baseline seed 0: 77.4 % (subset) after 5 epochs, 88 min of training, full test 76.70 %.

## 16_latency.png

Wall-clock time per training step (stages suite, median over runs of each run's p50 / p95), and each stage as a point of latency against throughput. Every stage trains the same batch, so lower step latency is higher throughput; ms per sample = step p50 / batch.

| stage | batch | step p50 ms | step p95 ms | ms per image | images/s |
|---|---|---|---|---|---|
| Baseline | 64 | 1002.4 | 1088.3 | 15.66 | 63.8 |

## 18_cost.png

Cost of training per stage. Energy = mean GPU board power (NVML, timed window) / samples per second; GPU only: CPU, RAM and the rest of the laptop are not metered. An epoch is the resnet50 training split, 75,750 images, at the median suite throughput (no evaluation, no first-step compile). 

| stage | power W | images/s | J per image | x less energy vs Baseline | min per epoch | Wh per epoch |
|---|---|---|---|---|---|---|
| Baseline | 35.4 | 63.8 | 0.555 | 1.00x | 19.8 | 11.7 |

## 20_amdahl_cpu_threads.png

Amdahl's law across CPU threads: ResNet-50 fwd+bwd on the CPU against PyTorch intra-op threads (cpu_threads.csv, best of the up/down passes), with the fit S(p) = 1/((1-f)+f/p) from ceilings.json.
