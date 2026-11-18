# Figures: Baseline vs 1a vs 1b vs 2a vs 2b vs 3a vs 3b vs 3c

- machine: `rtx4060-laptop_ultra9-185h`, suite `stages`; target `resnet50/stage3c_bf16`, previous `resnet50/stage3b_tf32`
- command: `uv run python -m analysis.stage_figures resnet50/stage3c_bf16`
- colours: Baseline `#2a78d6`, 1a `#eb6834`, 1b `#1baf7a`, 2a `#6250d6`, 2b `#eda100`, 3a `#e87ba4`, 3b `#008300`, 3c `#e34948`

## 01_throughput.png

Median throughput per stage, min-max whiskers; label = median and speedup over the baseline. Dashed: FP32 GPU-only ceiling 117.1 (ceilings.json).

| stage | images/s | min-max | step x | vs baseline | run CV |
|---|---|---|---|---|---|
| Baseline | 63.8 | 62.0-67.3 | - | 1.00x | 3.3% |
| 1a workers | 99.1 | 90.1-109.0 | 1.55x | 1.55x | 7.2% |
| 1b prefetch | 117.0 | 116.0-118.0 | 1.18x | 1.83x | 0.7% |
| 2a uint8 GPU | 117.8 | 117.3-117.9 | 1.01x | 1.85x | 0.2% |
| 2b shards | 117.8 | 117.7-117.9 | 1.00x | 1.85x | 0.1% |
| 3a no sync + cudnn.benchmark | 129.7 | 128.6-130.4 | 1.10x | 2.03x | 0.5% |
| 3b TF32 | 157.0 | 156.7-158.3 | 1.21x | 2.46x | 0.4% |
| 3c BF16 | 274.9 | 274.1-275.3 | 1.75x | 4.31x | 0.2% |

## 02_step_breakdown.png

Mean step time split into phases (median over runs of each run's per-phase mean; Other = mean step minus the phases).

| ms per step | Baseline | 1a workers | 1b prefetch | 2a uint8 GPU | 2b shards | 3a no sync + cudnn.benchmark | 3b TF32 | 3c BF16 |
|---|---|---|---|---|---|---|---|---|
| Step p50 (wall clock) | 1002.4 | 645.1 | 544.8 | 543.5 | 543.0 | 492.9 | 408.4 | 236.2 |
| GPU step p50 | 535.2 | 643.9 | 544.0 | 542.7 | 542.3 | 493.3 | 406.3 | 232.7 |
| Data wait | 466.1 | 0.9 | 0.8 | 0.7 | 0.7 | 0.5 | 0.5 | 0.4 |
| H2D copy on compute stream | 5.5 | 97.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Forward | 153.1 | 155.0 | 157.6 | 157.4 | 157.4 | 159.0 | 142.0 | 87.0 |
| Backward | 371.7 | 372.8 | 380.0 | 377.8 | 377.6 | 328.2 | 259.8 | 139.9 |
| Optimizer | 6.3 | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | 5.8 | 5.8 |
| Other | 0.3 | 13.0 | 1.9 | 0.9 | 0.9 | 0.0 | 0.0 | 0.0 |

## 03_phase_delta.png

Phase times from the timed suite, 3b TF32 vs 3c BF16: Forward 142.0 -> 87.0 ms (-54.9), Backward 259.8 -> 139.9 ms (-119.9), Optimizer 5.8 -> 5.8 ms (-0.1). Right: GPU time per profiled step in cuDNN/cuBLAS ranges (nsys_nvtx_gpu_proj_sum.csv, captures 20261117-2159 and 20261118-1446): cuDNN convolutions 227.8 -> 126.8 ms, cuDNN BatchNorm 85.5 -> 0.0 ms, cuBLAS GEMMs 91.7 -> 40.0 ms.

## 04_h2d_copy.png

Host-to-device copies per profiled step (nsys_cuda_gpu_mem_size_sum / _time_sum, latest capture per stage). Hatched = side-stream prefetcher, the copy overlaps compute: Baseline 38.5 MB in 4.1 ms (20261027-2228), 1a 38.5 MB in 51.1 ms (20261114-1210), 1b 38.5 MB in 3.8 ms (20261114-214046), 2a 9.6 MB in 1.0 ms (20261115-1506), 2b 9.6 MB in 1.0 ms (20261115-2015), 3a 9.6 MB in 0.9 ms (20261116-1715), 3b 9.6 MB in 1.0 ms (20261117-2159), 3c 9.6 MB in 1.0 ms (20261118-1446).

## 05_profile_counters.png

From each stage's latest nsys capture (20 profiled steps; shares and counts only): GPU busy = kernel time / profiled time; cudaStreamSynchronize calls per step; kernel launches per step. Baseline 65.8 % / 3 / 676, 1a 89.3 % / 3 / 676, 1b 99.3 % / 1 / 676, 2a 99.4 % / 1 / 679, 2b 99.4 % / 1 / 679, 3a 99.5 % / 0 / 716, 3b 99.4 % / 0 / 711, 3c 98.7 % / 0 / 955.

## 06_cpu.png

Left: CPU time of the trainer and its workers over the timed window / samples trained. Right: CPU utilisation of the whole machine. Baseline 159.5 core-ms, 58 %, 1a workers 18.7 core-ms, 22 %, 1b prefetch 16.4 core-ms, 16 %, 2a uint8 GPU 11.5 core-ms, 10 %, 2b shards 10.4 core-ms, 16 %, 3a no sync + cudnn.benchmark 2.0 core-ms, 12 %, 3b TF32 2.0 core-ms, 4 %, 3c BF16 1.8 core-ms, 7 %.

## 07_gpu_power_clock.png

Mean board power (dashed: limit), median SM clock and share of telemetry samples with the GPU power-capped, timed window: Baseline 35.4 W / 2055 MHz / 56 %, 1a 45.9 W / 1710 MHz / 94 %, 1b 49.8 W / 1650 MHz / 100 %, 2a 49.7 W / 1680 MHz / 100 %, 2b 49.8 W / 1680 MHz / 100 %, 3a 49.8 W / 1695 MHz / 100 %, 3b 49.9 W / 1740 MHz / 100 %, 3c 49.8 W / 1740 MHz / 100 %.

## 08_per_repeat.png

Each repeat in run order, stages 2b, 3a, 3b, 3c. Right: Backward (the phase that changed most from 3b to 3c).

## 09_runs_vs_clock.png

Each timed run's throughput against its median SM clock: a stage whose points rise with the clock is GPU-bound; 2b 1650-1680 MHz, 3a 1680-1770 MHz, 3b 1710-1755 MHz, 3c 1725-1755 MHz.

## 10_cold_cache.png

Warm (solid, stages suite) vs cold cache (hatched; step1_cold, step2_cold, RAMMap standby list emptied before each repeat): Baseline warm 63.8 (5 runs, data-wait 46.5 %); Baseline cold 71.2 (12 runs, data-wait 40.3 %); 2a warm 117.8 (5 runs, data-wait 0.1 %); 2a cold 117.8 (3 runs, data-wait 0.1 %); 2b warm 117.8 (5 runs, data-wait 0.1 %); 2b cold 117.3 (3 runs, data-wait 0.3 %).

## 11_loader_supply.png

Loader-only supply against workers (loader_supply.csv). Dashed: expected demand at the end of the ladder: ~450 images/s; GPU demand at 3c (BF16): 275 images/s. At 8 workers: baseline 1222, stage2a_uint8_gpu 2103, stage2b_shards 4608 images/s.

## 12_decode_cost.png

Per-image CPU cost of each input-pipeline step, one core, full-size JPEGs (machine_decode.csv).

## 13_stability.png

Every timed run of 2b shards, 3a no sync + cudnn.benchmark, 3b TF32, 3c BF16; CV = std/mean over the suite's runs: 2b 0.1%, 3a 0.5%, 3b 0.4%, 3c 0.2%. Squares: 3 cold-cache runs.

## 14_variance.png

Each timed run's samples/s as % from its stage's median (stages suite); CV = std/mean: Baseline 3.3%, 1a 7.2%, 1b 0.7%, 2a 0.2%, 2b 0.1%, 3a 0.5%, 3b 0.4%, 3c 0.2%. analysis.tables flags a step x within twice the larger CV as noise.

## 15_time_to_accuracy.png

Accuracy on the fixed eval subset after each epoch against cumulative training time (converge.csv); star = full test set at the end. Baseline seed 0: 77.4 % (subset) after 5 epochs, 88 min of training, full test 76.70 %; 1a workers seed 0: 77.1 % (subset) after 5 epochs, 59 min of training, full test 76.67 %; 1b prefetch seed 0: 77.3 % (subset) after 5 epochs, 54 min of training, full test 76.55 %; 2a uint8 GPU seed 0: 77.2 % (subset) after 5 epochs, 54 min of training, full test 76.65 %; 2b shards seed 0: 75.9 % (subset) after 5 epochs, 54 min of training, full test 75.33 %; 3a no sync + cudnn.benchmark seed 0: 75.1 % (subset) after 5 epochs, 49 min of training, full test 75.19 %; 3b TF32 seed 0: 75.8 % (subset) after 5 epochs, 41 min of training, full test 75.33 %; 3c BF16 seed 0: 75.5 % (subset) after 5 epochs, 23 min of training, full test 75.11 %.
