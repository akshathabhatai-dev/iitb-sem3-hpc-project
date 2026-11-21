# stage1b_prefetch · resnet50 · ncu · 2026-11-14 16:50

- commit: 2142dab (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool ncu -Kernels CUDAFunctor_add,wgrad_alg0_engine,threshold_kernel_impl`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `CUDAFunctor_add` | 4.7 | 91.4 | 0.0 | 0.8 | 80.8 | `void vectorized_elementwise_kernel<4, CUDAFunctor_add<float>, array<char *, 3>, 0>(int, T2, T3)` |
| 2 | `wgrad_alg0_engine` | 52.6 | 66.3 | 0.0 | 42.0 | 32.9 | `void wgrad_alg0_engine<float, 128, 6, 8, 3, 3, 5, 0, 512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 3 | `threshold_kernel_impl` | 5.8 | 95.7 | 0.0 | 0.7 | 79.5 | `void vectorized_elementwise_kernel<4, BinaryFunctor<float, float, float, void unnamed>::threshold_kernel_impl<float>(TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, array<char *, 3>, 0>(int, T2, T3)` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

- [ ] `sol_<i>.png`
- [ ] `roofline_<i>.png`
- [ ] `pipes_<i>.png`
