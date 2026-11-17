# stage3a_nosync · resnet50 · ncu · 2026-11-17 11:43

- machine: rtx4060-laptop_ultra9-185h
- commit: 6fe374c (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool ncu -Kernels wgrad_alg1_engine,splitK,dgrad_engine,wgrad_alg0_engine,CUDAFunctor_add,ampere_scudnn,BinaryFunctor,bn_bw_1C11`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `wgrad_alg1_engine` | 54.7 | 64.3 | 0.0 | 41.1 | 43.0 | `void wgrad_alg1_engine<float, float, 128, 6, 7, 3, 3, 5, 0, 0>(int, int, int, const T1 *, int, T2 *, const T1 *, kernel_grad_params, unsigned long long, int, float, float, int, int, int *, int *, int, int)` |
| 2 | `splitK` | 8.2 | 32.0 | 0.0 | 3.4 | 32.2 | `void splitKreduce_kernel<32, 16, int, float, float, float, float, 0, float, float, float, 1, 1, 0, 0>(cublasSplitKParams<T6>, const T4 *, const T10 *, T9 *, T5 *, const T6 *, const T6 *, const T11 *, const T4 *, T11 *, void *, long long, T6 *, int *, T6 *, T6 *, const T6 *, const T6 *, const T6 *, const T6 *, const T6 *)` |
| 3 | `dgrad_engine` | 72.0 | 81.6 | 0.0 | 52.7 | 39.9 | `void dgrad_engine<float, 512, 6, 5, 3, 3, 3, 0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |
| 4 | `wgrad_alg0_engine` | 55.7 | 59.9 | 0.0 | 45.4 | 32.9 | `void wgrad_alg0_engine<float, 128, 6, 8, 3, 3, 5, 0, 512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 5 | `CUDAFunctor_add` | 39.8 | 93.6 | 0.0 | 14.4 | 87.9 | `void elementwise_kernel<128, 2, void gpu_kernel_impl_nocast<CUDAFunctor_add<float>>(TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` |
| 6 | `ampere_scudnn` | 70.7 | 54.0 | 0.0 | 51.1 | 33.1 | `_5x_cudnn_ampere_scudnn_128x64_relu_medium_nn_v1` |
| 7 | `BinaryFunctor` | 45.0 | 91.9 | 0.0 | 17.8 | 88.8 | `void elementwise_kernel<128, 2, void gpu_kernel_impl_nocast<BinaryFunctor<float, float, float, DivFunctor<float>>>(TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` |
| 8 | `bn_bw_1C11` | 34.8 | 79.5 | 0.0 | 13.4 | 64.5 | `void bn_bw_1C11_singleread<float, 512, 1, 1, 2, 0>(bn_bw_1C11_args<T1>)` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

- [ ] `sol_<i>.png`
- [ ] `roofline_<i>.png`
- [ ] `pipes_<i>.png`
