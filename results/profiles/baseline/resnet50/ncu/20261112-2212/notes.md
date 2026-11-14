# baseline · resnet50 · ncu · 2026-11-12 22:14

- commit: 4e5e36d (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage baseline -Tool ncu -Kernels wgrad_alg0_engine,CUDAFunctor_add,dgrad_engine,ampere_scudnn`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `wgrad_alg0_engine` | 53.0 | 52.9 | 0.0 | 42.3 | 32.9 | `void wgrad_alg0_engine<float, 128, 6, 8, 3, 3, 5, 0, 512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 2 | `CUDAFunctor_add` | 6.9 | 91.7 | 0.0 | 1.2 | 83.5 | `void vectorized_elementwise_kernel<4, CUDAFunctor_add<float>, array<char *, 3>, 0>(int, T2, T3)` |
| 3 | `dgrad_engine` | 70.8 | 80.1 | 0.0 | 51.8 | 38.4 | `void dgrad_engine<float, 512, 6, 5, 3, 3, 3, 0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |
| 4 | `ampere_scudnn` | 73.3 | 55.5 | 0.0 | 52.5 | 24.8 | `_5x_cudnn_ampere_scudnn_128x64_relu_xregs_large_nn_v1` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

- [ ] `sol_<i>.png`
- [ ] `roofline_<i>.png`
- [ ] `pipes_<i>.png`
