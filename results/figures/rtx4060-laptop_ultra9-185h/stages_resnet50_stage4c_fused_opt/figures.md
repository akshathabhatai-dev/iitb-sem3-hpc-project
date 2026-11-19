# Figures: Baseline vs 1a vs 1b vs 2a vs 2b vs 3a vs 3b vs 3c vs 4a vs 4b vs 4c

- machine: `rtx4060-laptop_ultra9-185h`, suite `stages`; target `resnet50/stage4c_fused_opt`, previous `resnet50/stage4b_compile`
- command: `uv run python -m analysis.stage_figures resnet50/stage4c_fused_opt`
- colours: Baseline `#2a78d6`, 1a `#eb6834`, 1b `#1baf7a`, 2a `#6250d6`, 2b `#eda100`, 3a `#e87ba4`, 3b `#008300`, 3c `#e34948`, 4a `#0f9ba8`, 4b `#9a6a2f`, 4c `#5b6b7c`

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
| 4a channels_last | 328.4 | 322.6-329.6 | 1.19x | 5.15x | 0.9% |
| 4b torch.compile | 352.4 | 345.3-353.9 | 1.07x | 5.52x | 1.0% |
| 4c fused optimizer | 358.0 | 356.9-358.8 | 1.02x | 5.61x | 0.2% |

## 02_step_breakdown.png

Mean step time split into phases (median over runs of each run's per-phase mean; Other = mean step minus the phases).

| ms per step | Baseline | 1a workers | 1b prefetch | 2a uint8 GPU | 2b shards | 3a no sync + cudnn.benchmark | 3b TF32 | 3c BF16 | 4a channels_last | 4b torch.compile | 4c fused optimizer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Step p50 (wall clock) | 1002.4 | 645.1 | 544.8 | 543.5 | 543.0 | 492.9 | 408.4 | 236.2 | 194.0 | 178.8 | 175.0 |
| GPU step p50 | 535.2 | 643.9 | 544.0 | 542.7 | 542.3 | 493.3 | 406.3 | 232.7 | 194.8 | 181.7 | 178.8 |
| Data wait | 466.1 | 0.9 | 0.8 | 0.7 | 0.7 | 0.5 | 0.5 | 0.4 | 0.5 | 0.5 | 0.5 |
| H2D copy on compute stream | 5.5 | 97.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Forward | 153.1 | 155.0 | 157.6 | 157.4 | 157.4 | 159.0 | 142.0 | 87.0 | 73.8 | 55.2 | 55.4 |
| Backward | 371.7 | 372.8 | 380.0 | 377.8 | 377.6 | 328.2 | 259.8 | 139.9 | 115.4 | 120.6 | 121.2 |
| Optimizer | 6.3 | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | 5.8 | 5.8 | 5.7 | 5.8 | 2.1 |
| Other | 0.3 | 13.0 | 1.9 | 0.9 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 03_phase_delta.png

Phase times from the timed suite, 4b torch.compile vs 4c fused optimizer: Forward 55.2 -> 55.4 ms (+0.3), Backward 120.6 -> 121.2 ms (+0.6), Optimizer 5.8 -> 2.1 ms (-3.7). Right: GPU time per profiled step in cuDNN/cuBLAS ranges (nsys_nvtx_gpu_proj_sum.csv, captures 20261119-1534 and 20261119-1537): cuDNN convolutions 94.1 -> 100.0 ms, cuBLAS GEMMs 37.2 -> 36.8 ms.

## 04_h2d_copy.png

Host-to-device copies per profiled step (nsys_cuda_gpu_mem_size_sum / _time_sum, latest capture per stage). Hatched = side-stream prefetcher, the copy overlaps compute: Baseline 38.5 MB in 4.1 ms (20261027-2228), 1a 38.5 MB in 51.1 ms (20261114-1210), 1b 38.5 MB in 3.8 ms (20261114-214046), 2a 9.6 MB in 1.0 ms (20261115-1506), 2b 9.6 MB in 1.0 ms (20261115-2015), 3a 9.6 MB in 0.9 ms (20261116-1715), 3b 9.6 MB in 1.0 ms (20261117-2159), 3c 9.6 MB in 1.0 ms (20261118-1446), 4a 9.6 MB in 0.9 ms (20261119-0005), 4b 9.6 MB in 0.9 ms (20261119-1534), 4c 9.6 MB in 0.9 ms (20261119-1537).

## 05_profile_counters.png

From each stage's latest nsys capture (20 profiled steps; shares and counts only): GPU busy = kernel time / profiled time; cudaStreamSynchronize calls per step; kernel launches per step. Baseline 65.8 % / 3 / 676, 1a 89.3 % / 3 / 676, 1b 99.3 % / 1 / 676, 2a 99.4 % / 1 / 679, 2b 99.4 % / 1 / 679, 3a 99.5 % / 0 / 716, 3b 99.4 % / 0 / 711, 3c 98.7 % / 0 / 955, 4a 98.8 % / 0 / 894, 4b 98.6 % / 0 / 753, 4c 98.4 % / 0 / 753.

## 06_cpu.png

Left: CPU time of the trainer and its workers over the timed window / samples trained. Right: CPU utilisation of the whole machine. Baseline 159.5 core-ms, 58 %, 1a workers 18.7 core-ms, 22 %, 1b prefetch 16.4 core-ms, 16 %, 2a uint8 GPU 11.5 core-ms, 10 %, 2b shards 10.4 core-ms, 16 %, 3a no sync + cudnn.benchmark 2.0 core-ms, 12 %, 3b TF32 2.0 core-ms, 4 %, 3c BF16 1.8 core-ms, 7 %, 4a channels_last 2.2 core-ms, 7 %, 4b torch.compile 1.9 core-ms, 8 %, 4c fused optimizer 1.7 core-ms, 8 %.

## 07_gpu_power_clock.png

Mean board power (dashed: limit), median SM clock and share of telemetry samples with the GPU power-capped, timed window: Baseline 35.4 W / 2055 MHz / 56 %, 1a 45.9 W / 1710 MHz / 94 %, 1b 49.8 W / 1650 MHz / 100 %, 2a 49.7 W / 1680 MHz / 100 %, 2b 49.8 W / 1680 MHz / 100 %, 3a 49.8 W / 1695 MHz / 100 %, 3b 49.9 W / 1740 MHz / 100 %, 3c 49.8 W / 1740 MHz / 100 %, 4a 49.8 W / 1740 MHz / 100 %, 4b 49.7 W / 1770 MHz / 100 %, 4c 49.7 W / 1770 MHz / 100 %.

## 08_per_repeat.png

Each repeat in run order, stages 3c, 4a, 4b, 4c. Right: Optimizer (the phase that changed most from 4b to 4c).

## 09_runs_vs_clock.png

Each timed run's throughput against its median SM clock: a stage whose points rise with the clock is GPU-bound; 3c 1725-1755 MHz, 4a 1725-1755 MHz, 4b 1740-1785 MHz, 4c 1755-1785 MHz.

## 10_cold_cache.png

Warm (solid, stages suite) vs cold cache (hatched; step1_cold, step2_cold, RAMMap standby list emptied before each repeat): Baseline warm 63.8 (5 runs, data-wait 46.5 %); Baseline cold 71.2 (12 runs, data-wait 40.3 %); 2a warm 117.8 (5 runs, data-wait 0.1 %); 2a cold 117.8 (3 runs, data-wait 0.1 %); 2b warm 117.8 (5 runs, data-wait 0.1 %); 2b cold 117.3 (3 runs, data-wait 0.3 %).

## 11_loader_supply.png

Loader-only supply against workers (loader_supply.csv). Dashed: expected demand at the end of the ladder: ~450 images/s; GPU demand at 4c (BF16): 358 images/s. At 8 workers: baseline 1222, stage2a_uint8_gpu 2103, stage2b_shards 4608 images/s.

## 12_decode_cost.png

Per-image CPU cost of each input-pipeline step, one core, full-size JPEGs (machine_decode.csv).

## 13_stability.png

Every timed run of 3c BF16, 4a channels_last, 4b torch.compile, 4c fused optimizer; CV = std/mean over the suite's runs: 3c 0.2%, 4a 0.9%, 4b 1.0%, 4c 0.2%.

## 14_variance.png

Each timed run's samples/s as % from its stage's median (stages suite); CV = std/mean: Baseline 3.3%, 1a 7.2%, 1b 0.7%, 2a 0.2%, 2b 0.1%, 3a 0.5%, 3b 0.4%, 3c 0.2%, 4a 0.9%, 4b 1.0%, 4c 0.2%. analysis.tables flags a step x within twice the larger CV as noise.

## 15_time_to_accuracy.png

Accuracy on the fixed eval subset after each epoch against cumulative training time (converge.csv); star = full test set at the end. Baseline seed 0: 77.4 % (subset) after 5 epochs, 88 min of training, full test 76.70 %; 1a workers seed 0: 77.1 % (subset) after 5 epochs, 59 min of training, full test 76.67 %; 1b prefetch seed 0: 77.3 % (subset) after 5 epochs, 54 min of training, full test 76.55 %; 2a uint8 GPU seed 0: 77.2 % (subset) after 5 epochs, 54 min of training, full test 76.65 %; 2b shards seed 0: 75.9 % (subset) after 5 epochs, 54 min of training, full test 75.33 %; 3a no sync + cudnn.benchmark seed 0: 75.1 % (subset) after 5 epochs, 49 min of training, full test 75.19 %; 3b TF32 seed 0: 75.8 % (subset) after 5 epochs, 41 min of training, full test 75.33 %; 3c BF16 seed 0: 75.5 % (subset) after 5 epochs, 23 min of training, full test 75.11 %; 4a channels_last seed 0: 76.0 % (subset) after 5 epochs, 20 min of training, full test 75.25 %; 4b torch.compile seed 0: 75.4 % (subset) after 5 epochs, 18 min of training, full test 74.82 %; 4c fused optimizer seed 0: 75.7 % (subset) after 5 epochs, 18 min of training, full test 75.10 %.

## 16_latency.png

Wall-clock time per training step (stages suite, median over runs of each run's p50 / p95), and each stage as a point of latency against throughput. Every stage trains the same batch, so lower step latency is higher throughput; ms per sample = step p50 / batch.

| stage | batch | step p50 ms | step p95 ms | ms per image | images/s |
|---|---|---|---|---|---|
| Baseline | 64 | 1002.4 | 1088.3 | 15.66 | 63.8 |
| 1a workers | 64 | 645.1 | 676.6 | 10.08 | 99.1 |
| 1b prefetch | 64 | 544.8 | 550.5 | 8.51 | 117.0 |
| 2a uint8 GPU | 64 | 543.5 | 545.7 | 8.49 | 117.8 |
| 2b shards | 64 | 543.0 | 545.6 | 8.49 | 117.8 |
| 3a no sync + cudnn.benchmark | 64 | 492.9 | 501.6 | 7.70 | 129.7 |
| 3b TF32 | 64 | 408.4 | 418.3 | 6.38 | 157.0 |
| 3c BF16 | 64 | 236.2 | 239.6 | 3.69 | 274.9 |
| 4a channels_last | 64 | 194.0 | 205.2 | 3.03 | 328.4 |
| 4b torch.compile | 64 | 178.8 | 189.6 | 2.79 | 352.4 |
| 4c fused optimizer | 64 | 175.0 | 190.5 | 2.73 | 358.0 |

## 17_batch_scaling.png

tools.max_batch rows (resnet50, BF16, channels_last=True, git 4e5e36d; median per batch of 1 sweeps): one synthetic batch resident on the GPU, so no input pipeline and no clock plateau protocol; a scaling shape, not a suite speed. Diamond: 4c in the timed suite at batch 64, wall p50 175.0 ms (GPU step p50 178.8 ms), 358.0 images/s. batch 8: 32.5 ms, 246/s, batch 16: 49.9 ms, 321/s, batch 32: 95.4 ms, 336/s, batch 64: 193.9 ms, 330/s, batch 128: 388.7 ms, 329/s, batch 160: 493.1 ms, 324/s.

## 18_cost.png

Cost of training per stage. Energy = mean GPU board power (NVML, timed window) / samples per second; GPU only: CPU, RAM and the rest of the laptop are not metered. An epoch is the resnet50 training split, 75,750 images, at the median suite throughput (no evaluation, no first-step compile). 

| stage | power W | images/s | J per image | x less energy vs Baseline | min per epoch | Wh per epoch |
|---|---|---|---|---|---|---|
| Baseline | 35.4 | 63.8 | 0.555 | 1.00x | 19.8 | 11.7 |
| 1a workers | 45.9 | 99.1 | 0.463 | 1.20x | 12.7 | 9.7 |
| 1b prefetch | 49.8 | 117.0 | 0.425 | 1.31x | 10.8 | 9.0 |
| 2a uint8 GPU | 49.7 | 117.8 | 0.422 | 1.32x | 10.7 | 8.9 |
| 2b shards | 49.8 | 117.8 | 0.422 | 1.32x | 10.7 | 8.9 |
| 3a no sync + cudnn.benchmark | 49.8 | 129.7 | 0.384 | 1.45x | 9.7 | 8.1 |
| 3b TF32 | 49.9 | 157.0 | 0.318 | 1.75x | 8.0 | 6.7 |
| 3c BF16 | 49.8 | 274.9 | 0.181 | 3.07x | 4.6 | 3.8 |
| 4a channels_last | 49.8 | 328.4 | 0.151 | 3.67x | 3.8 | 3.2 |
| 4b torch.compile | 49.7 | 352.4 | 0.141 | 3.94x | 3.6 | 3.0 |
| 4c fused optimizer | 49.7 | 358.0 | 0.139 | 4.00x | 3.5 | 2.9 |

## 19_amdahl.png

Amdahl's law per change, from the per-phase step times of figure 02 (Other included, so the phases add up to the mean step): p = share of the previous stage's step in the phases that got faster by more than 1% of that step (smaller moves are noise), s = how much faster they got, prediction 1/((1-p)+p/s), limit 1/(1-p) = those phases costing nothing. Measured = ratio of median samples/s. Measured below the prediction = phases that got slower (last column, ms per step) or wall-clock vs CUDA-event differences. Left: "max" is printed only below 10x; a larger limit means p is near 1 (the change sped up almost the whole step), which is no reachable ceiling (see the table). Right: the target's change as a curve over s; dashed: if only 4c's GPU compute (forward + backward + optimizer, p = 0.997) got faster, the whole step could gain at most 340.2x.

| change | phases that got faster | p | s | predicted | measured | limit | slower phases ms |
|---|---|---|---|---|---|---|---|
| Baseline → 1a | Data wait | 0.465 | 509.24x | 1.865x | 1.553x | 1.87x | +104.8 |
| 1a → 1b | H2D copy on compute stream, Other | 0.171 | 55.84x | 1.202x | 1.181x | 1.21x | +7.2 |
| 1b → 2a | - | 0.000 | 1.00x | 1.000x | 1.007x | 1.00x | +0.0 |
| 2a → 2b | - | 0.000 | 1.00x | 1.000x | 1.001x | 1.00x | +0.0 |
| 2b → 3a | Backward | 0.695 | 1.15x | 1.100x | 1.101x | 3.28x | +0.0 |
| 3a → 3b | Forward, Backward | 0.986 | 1.21x | 1.209x | 1.210x | 70.72x | +0.0 |
| 3b → 3c | Forward, Backward | 0.984 | 1.77x | 1.749x | 1.751x | 64.48x | +0.0 |
| 3c → 4a | Forward, Backward | 0.973 | 1.20x | 1.193x | 1.195x | 37.44x | +0.0 |
| 4a → 4b | Forward | 0.378 | 1.34x | 1.105x | 1.073x | 1.61x | +5.3 |
| 4b → 4c | Optimizer | 0.032 | 2.74x | 1.021x | 1.016x | 1.03x | +0.0 |

## 20_amdahl_cpu_threads.png

Amdahl's law across CPU threads: ResNet-50 fwd+bwd on the CPU against PyTorch intra-op threads (cpu_threads.csv, best of the up/down passes), with the fit S(p) = 1/((1-f)+f/p) from ceilings.json.
