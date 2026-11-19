# stage3a_nosync · resnet50 · ncu · 2026-11-17 20:09

- machine: rtx4060-laptop_ultra9-185h
- commit: 6fe374c (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool ncu -Kernels splitK_interior`
- saw: `scudnn_128x64_stridedB_splitK_interior` (the split-K convolution `cudnn_benchmark` picked) is FP32 FMA work: 41 % FMA, Tensor (All) 0 %, 50 % SM and 73 % memory at only 24 % occupancy. It leans to memory, with no tensor cores until 3b

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `splitK_interior` | 49.6 | 72.8 | 0.0 | 40.7 | 23.6 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_splitK_interior_nn_v1` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

Saved per kernel in a folder named after its `-Kernels` regex, not as `sol_<i>.png` / `roofline_<i>.png` / `pipes_<i>.png`. *GPU Throughput Chart* is the sol view, the *Roofline* files the roofline, *Compute Workload Analysis* the pipes.

- [x] `splitK_interior/`: [`GPU Throughput Chart.png`](<splitK_interior/GPU Throughput Chart.png>), [`Rooflines Overview.png`](<splitK_interior/Rooflines Overview.png>), [`Roofline Single Precision.png`](<splitK_interior/Roofline Single Precision.png>), [`Roofline Tensor Core.png`](<splitK_interior/Roofline Tensor Core.png>), [`Compute Workload Analysis - Elapsed cycle.png`](<splitK_interior/Compute Workload Analysis - Elapsed cycle.png>), [`Compute Workload Analysis - Active cycle.png`](<splitK_interior/Compute Workload Analysis - Active cycle.png>), [`Memory Workload Analysis.png`](<splitK_interior/Memory Workload Analysis.png>), [`Occupancy.png`](<splitK_interior/Occupancy.png>)
