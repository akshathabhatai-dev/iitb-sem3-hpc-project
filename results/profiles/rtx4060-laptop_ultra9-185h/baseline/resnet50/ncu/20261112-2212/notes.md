# baseline · resnet50 · ncu · 2026-11-12 22:14

- commit: 4e5e36d (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage baseline -Tool ncu -Kernels wgrad_alg0_engine,CUDAFunctor_add,dgrad_engine,ampere_scudnn`
- saw: All four kernels are FP32 with Tensor (All) 0 %. The cuDNN convolution kernels (`wgrad_alg0_engine`, `dgrad_engine`, `scudnn`) run at 53–73 % SM and 53–80 % memory throughput with 25–38 % occupancy; ncu flags them as a *Latency Issue*. `wgrad_alg0_engine` reaches 39 % of the FP32 peak at ~168 FLOP/byte, right of the ridge (compute side). `CUDAFunctor_add` is purely DRAM-bound: 92 % memory, 7 % SM

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `wgrad_alg0_engine` | 53.0 | 52.9 | 0.0 | 42.3 | 32.9 | `void wgrad_alg0_engine<float, 128, 6, 8, 3, 3, 5, 0, 512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 2 | `CUDAFunctor_add` | 6.9 | 91.7 | 0.0 | 1.2 | 83.5 | `void vectorized_elementwise_kernel<4, CUDAFunctor_add<float>, array<char *, 3>, 0>(int, T2, T3)` |
| 3 | `dgrad_engine` | 70.8 | 80.1 | 0.0 | 51.8 | 38.4 | `void dgrad_engine<float, 512, 6, 5, 3, 3, 3, 0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |
| 4 | `ampere_scudnn` | 73.3 | 55.5 | 0.0 | 52.5 | 24.8 | `_5x_cudnn_ampere_scudnn_128x64_relu_xregs_large_nn_v1` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

Saved per kernel in a folder named after its `-Kernels` regex, not as `sol_<i>.png` / `roofline_<i>.png` / `pipes_<i>.png`. *GPU Throughput Chart* is the sol view, the *Roofline* files the roofline, *Compute Workload Analysis* the pipes.

- [x] `wgrad_alg0_engine/`: [`GPU Throughput Chart.png`](<wgrad_alg0_engine/GPU Throughput Chart.png>), [`Rooflines Overview.png`](<wgrad_alg0_engine/Rooflines Overview.png>), [`Roofline Single Precision.png`](<wgrad_alg0_engine/Roofline Single Precision.png>), [`Roofline Tensor Core.png`](<wgrad_alg0_engine/Roofline Tensor Core.png>), [`Compute Workload Analysis - Elapsed cycle.png`](<wgrad_alg0_engine/Compute Workload Analysis - Elapsed cycle.png>), [`Compute Workload Analysis - Active cycle.png`](<wgrad_alg0_engine/Compute Workload Analysis - Active cycle.png>), [`Memory Workload Analysis.png`](<wgrad_alg0_engine/Memory Workload Analysis.png>), [`Occupancy.png`](<wgrad_alg0_engine/Occupancy.png>), [`Rooflines Overview-with value.png`](<wgrad_alg0_engine/Rooflines Overview-with value.png>)
- [x] `CUDAFunctor_add/`: [`GPU Throughput Chart.png`](<CUDAFunctor_add/GPU Throughput Chart.png>), [`Rooflines Overview.png`](<CUDAFunctor_add/Rooflines Overview.png>), [`Roofline Single Precision.png`](<CUDAFunctor_add/Roofline Single Precision.png>), [`Roofline Tensor Core.png`](<CUDAFunctor_add/Roofline Tensor Core.png>), [`Compute Workload Analysis - Elapsed cycle.png`](<CUDAFunctor_add/Compute Workload Analysis - Elapsed cycle.png>), [`Compute Workload Analysis - Active cycle.png`](<CUDAFunctor_add/Compute Workload Analysis - Active cycle.png>), [`Memory Workload Analysis.png`](<CUDAFunctor_add/Memory Workload Analysis.png>), [`Occupancy.png`](<CUDAFunctor_add/Occupancy.png>)
- [x] `dgrad_engine/`: [`GPU Throughput Chart.png`](<dgrad_engine/GPU Throughput Chart.png>), [`Rooflines Overview.png`](<dgrad_engine/Rooflines Overview.png>), [`Roofline Single Precision.png`](<dgrad_engine/Roofline Single Precision.png>), [`Roofline Tensor Core.png`](<dgrad_engine/Roofline Tensor Core.png>), [`Compute Workload Analysis - Elapsed cycle.png`](<dgrad_engine/Compute Workload Analysis - Elapsed cycle.png>), [`Compute Workload Analysis - Active cycle.png`](<dgrad_engine/Compute Workload Analysis - Active cycle.png>), [`Memory Workload Analysis.png`](<dgrad_engine/Memory Workload Analysis.png>), [`Occupancy.png`](<dgrad_engine/Occupancy.png>)
- [x] `ampere_scudnn/`: [`GPU Throughput Chart.png`](<ampere_scudnn/GPU Throughput Chart.png>), [`Rooflines Overview.png`](<ampere_scudnn/Rooflines Overview.png>), [`Roofline Single Precision.png`](<ampere_scudnn/Roofline Single Precision.png>), [`Roofline Tensor Core.png`](<ampere_scudnn/Roofline Tensor Core.png>), [`Compute Workload Analysis - Elapsed cycle.png`](<ampere_scudnn/Compute Workload Analysis - Elapsed cycle.png>), [`Compute Workload Analysis - Active cycle.png`](<ampere_scudnn/Compute Workload Analysis - Active cycle.png>), [`Memory Workload Analysis.png`](<ampere_scudnn/Memory Workload Analysis.png>), [`Occupancy.png`](<ampere_scudnn/Occupancy.png>)

`wgrad_alg0_engine/Rooflines Overview-with value.png` shows the achieved-value tooltip: 167.9 FLOP/byte, 3.9 TFLOP/s. `ncu_baseline_analysis.pdf` is the written analysis.
