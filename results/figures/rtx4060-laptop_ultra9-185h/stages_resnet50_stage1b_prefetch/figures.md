# Figures: Baseline vs 1a vs 1b

- machine: `rtx4060-laptop_ultra9-185h`, suite `stages`; target `resnet50/stage1b_prefetch`, previous `resnet50/stage1a_workers`
- command: `uv run python -m analysis.stage_figures resnet50/stage1b_prefetch`
- colours: Baseline `#2a78d6`, 1a `#eb6834`, 1b `#1baf7a`

## 01_throughput.png

Median throughput per stage, min-max whiskers; label = median and speedup over the baseline. Dashed: FP32 GPU-only ceiling 117.1 (ceilings.json).

| stage | images/s | min-max | step x | vs baseline | run CV |
|---|---|---|---|---|---|
| Baseline | 63.8 | 62.0-67.3 | - | 1.00x | 3.3% |
| 1a workers | 99.1 | 90.1-109.0 | 1.55x | 1.55x | 7.2% |
| 1b prefetch | 117.0 | 116.0-118.0 | 1.18x | 1.83x | 0.7% |

## 02_step_breakdown.png

Mean step time split into phases (median over runs of each run's per-phase mean; Other = mean step minus the phases).

| ms per step | Baseline | 1a workers | 1b prefetch |
|---|---|---|---|
| Step p50 (wall clock) | 1002.4 | 645.1 | 544.8 |
| GPU step p50 | 535.2 | 643.9 | 544.0 |
| Data wait | 466.1 | 0.9 | 0.8 |
| H2D copy on compute stream | 5.5 | 97.7 | 0.0 |
| Forward | 153.1 | 155.0 | 157.6 |
| Backward | 371.7 | 372.8 | 380.0 |
| Optimizer | 6.3 | 6.5 | 6.5 |
| Other | 0.3 | 13.0 | 1.9 |

## 03_phase_delta.png

Phase times from the timed suite, 1a workers vs 1b prefetch: H2D copy on compute stream 97.7 -> 0.0 ms (-97.6), Forward 155.0 -> 157.6 ms (+2.6), Backward 372.8 -> 380.0 ms (+7.2), Optimizer 6.5 -> 6.5 ms (+0.0). Right: GPU time per profiled step in cuDNN/cuBLAS ranges (nsys_nvtx_gpu_proj_sum.csv, captures 20261114-1210 and 20261114-214046): cuDNN convolutions 339.4 -> 353.8 ms, cuDNN BatchNorm 91.2 -> 93.3 ms, cuBLAS GEMMs 20.0 -> 20.9 ms.

## 04_h2d_copy.png

Host-to-device copies per profiled step (nsys_cuda_gpu_mem_size_sum / _time_sum, latest capture per stage). Hatched = side-stream prefetcher, the copy overlaps compute: Baseline 38.5 MB in 4.1 ms (20261027-2228), 1a 38.5 MB in 51.1 ms (20261114-1210), 1b 38.5 MB in 3.8 ms (20261114-214046).

## 05_profile_counters.png

From each stage's latest nsys capture (20 profiled steps; shares and counts only): GPU busy = kernel time / profiled time; cudaStreamSynchronize calls per step; kernel launches per step. Baseline 65.8 % / 3 / 676, 1a 89.3 % / 3 / 676, 1b 99.3 % / 1 / 676.

## 06_cpu.png

Left: CPU time of the trainer and its workers over the timed window / samples trained. Right: CPU utilisation of the whole machine. Baseline 159.5 core-ms, 58 %, 1a workers 18.7 core-ms, 22 %, 1b prefetch 16.4 core-ms, 16 %.

## 07_gpu_power_clock.png

Mean board power (dashed: limit), median SM clock and share of telemetry samples with the GPU power-capped, timed window: Baseline 35.4 W / 2055 MHz / 56 %, 1a 45.9 W / 1710 MHz / 94 %, 1b 49.8 W / 1650 MHz / 100 %.

## 08_per_repeat.png

Each repeat in run order, stages Baseline, 1a, 1b. Right: H2D copy on compute stream (the phase that changed most from 1a to 1b).

## 09_runs_vs_clock.png

Each timed run's throughput against its median SM clock: a stage whose points rise with the clock is GPU-bound; Baseline 1935-2085 MHz, 1a 1710-1755 MHz, 1b 1635-1680 MHz.

## 10_cold_cache.png

Warm (solid, stages suite) vs cold cache (hatched; step1_cold, RAMMap standby list emptied before each repeat): Baseline warm 63.8 (5 runs, data-wait 46.5 %); Baseline cold 71.2 (12 runs, data-wait 40.3 %).

## 11_loader_supply.png

Loader-only supply against workers (loader_supply.csv). Dashed: expected demand at the end of the ladder: ~450 images/s; GPU demand at 1b (FP32): 117 images/s. At 8 workers: baseline 1222 images/s.

## 12_decode_cost.png

Per-image CPU cost of each input-pipeline step, one core, full-size JPEGs (machine_decode.csv).

## 13_stability.png

Every timed run of Baseline, 1a workers, 1b prefetch; CV = std/mean over the suite's runs: Baseline 3.3%, 1a 7.2%, 1b 0.7%. Squares: 12 cold-cache runs.

## 14_variance.png

Each timed run's samples/s as % from its stage's median (stages suite); CV = std/mean: Baseline 3.3%, 1a 7.2%, 1b 0.7%. analysis.tables flags a step x within twice the larger CV as noise.

## 15_time_to_accuracy.png

Accuracy on the fixed eval subset after each epoch against cumulative training time (converge.csv); star = full test set at the end. Baseline seed 0: 77.4 % (subset) after 5 epochs, 88 min of training, full test 76.70 %; 1a workers seed 0: 77.1 % (subset) after 5 epochs, 59 min of training, full test 76.67 %; 1b prefetch seed 0: 77.3 % (subset) after 5 epochs, 54 min of training, full test 76.55 %.

## 16_latency.png

Wall-clock time per training step (stages suite, median over runs of each run's p50 / p95), and each stage as a point of latency against throughput. Every stage trains the same batch, so lower step latency is higher throughput; ms per sample = step p50 / batch.

| stage | batch | step p50 ms | step p95 ms | ms per image | images/s |
|---|---|---|---|---|---|
| Baseline | 64 | 1002.4 | 1088.3 | 15.66 | 63.8 |
| 1a workers | 64 | 645.1 | 676.6 | 10.08 | 99.1 |
| 1b prefetch | 64 | 544.8 | 550.5 | 8.51 | 117.0 |

## 18_cost.png

Cost of training per stage. Energy = mean GPU board power (NVML, timed window) / samples per second; GPU only: CPU, RAM and the rest of the laptop are not metered. An epoch is the resnet50 training split, 75,750 images, at the median suite throughput (no evaluation, no first-step compile). 

| stage | power W | images/s | J per image | x less energy vs Baseline | min per epoch | Wh per epoch |
|---|---|---|---|---|---|---|
| Baseline | 35.4 | 63.8 | 0.555 | 1.00x | 19.8 | 11.7 |
| 1a workers | 45.9 | 99.1 | 0.463 | 1.20x | 12.7 | 9.7 |
| 1b prefetch | 49.8 | 117.0 | 0.425 | 1.31x | 10.8 | 9.0 |

## 19_amdahl.png

Amdahl's law per change, from the per-phase step times of figure 02 (Other included, so the phases add up to the mean step): p = share of the previous stage's step in the phases that got faster by more than 1% of that step (smaller moves are noise), s = how much faster they got, prediction 1/((1-p)+p/s), limit 1/(1-p) = those phases costing nothing. Measured = ratio of median samples/s. Measured below the prediction = phases that got slower (last column, ms per step) or wall-clock vs CUDA-event differences. Right: the target's change as a curve over s; dashed: if only 1b's GPU compute (forward + backward + optimizer, p = 0.995) got faster, the whole step could gain at most 194.0x.

| change | phases that got faster | p | s | predicted | measured | limit | slower phases ms |
|---|---|---|---|---|---|---|---|
| Baseline → 1a | Data wait | 0.465 | 509.24x | 1.865x | 1.553x | 1.87x | +104.8 |
| 1a → 1b | H2D copy on compute stream, Other | 0.171 | 55.84x | 1.202x | 1.181x | 1.21x | +7.2 |

## 20_amdahl_cpu_threads.png

Amdahl's law across CPU threads: ResNet-50 fwd+bwd on the CPU against PyTorch intra-op threads (cpu_threads.csv, best of the up/down passes), with the fit S(p) = 1/((1-f)+f/p) from ceilings.json.

## 21_worker_choice.png

How the worker count follows from loader_supply.csv (loader only, no GPU work, 30 s per point; 0 workers left out). GPU demand per pipeline = the fastest measured stage it feeds in the stages suite; the last pipeline is also judged against the ~450 images/s end-of-ladder estimate. Rule (RUNBOOK §2.1): the smallest count in the efficient part of the curve whose supply is at least 3x the demand of every stage it feeds; more workers only add throughput the GPU cannot consume. Smallest count meeting 3x: Baseline 2, 2a 1, 2b 1, 2b projected 2. Chosen: 8 (shaded): the margin column below leaves room for cold-cache runs and a faster GPU later, while past it each added worker brings fewer images/s and costs more CPU per image (the CPU has 6 P-cores; further workers share slower E-cores and one power budget).

| pipeline | GPU demand images/s | supply at 8 | margin | vs estimate | efficiency | gain per worker | CPU ms per image | machine CPU |
|---|---|---|---|---|---|---|---|---|
| JPEG files, float (Base) | 117 | 1222 | 10.4x | - | 62 % | 107 | 6.3 | 52 % |
| JPEG files, uint8 (2a) | 118 | 2103 | 17.9x | - | 68 % | 178 | 3.7 | 52 % |
| shards, uint8 (2b) | 275 | 4608 | 16.8x | 10.2x | 68 % | 309 | 1.8 | 48 % |
