# stage3b_tf32 · resnet50 · ncu · 2026-11-17 22:15

- machine: rtx4060-laptop_ultra9-185h
- commit: 4308db6 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool ncu -Kernels CUDAFunctor_add,ampere_scudnn,BinaryFunctor,bn_bw_1C11,256x64_16x4_nt,bn_bw_1C11_kernel_new,256x64_16x4_nn`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `CUDAFunctor_add` | 39.8 | 93.8 | 0.0 | 14.4 | 88.5 | `void elementwise_kernel<128, 2, void gpu_kernel_impl_nocast<CUDAFunctor_add<float>>(TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` |
| 2 | `ampere_scudnn` | 73.3 | 55.5 | 0.0 | 52.5 | 24.8 | `_5x_cudnn_ampere_scudnn_128x64_relu_xregs_large_nn_v1` |
| 3 | `BinaryFunctor` | 45.0 | 92.0 | 0.0 | 17.8 | 88.6 | `void elementwise_kernel<128, 2, void gpu_kernel_impl_nocast<BinaryFunctor<float, float, float, DivFunctor<float>>>(TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)` |
| 4 | `bn_bw_1C11` | 36.3 | 82.9 | 0.0 | 14.0 | 63.1 | `void bn_bw_1C11_singleread<float, 512, 1, 1, 2, 0>(bn_bw_1C11_args<T1>)` |
| 5 | `256x64_16x4_nt` | 44.6 | 31.3 | 44.6 | 3.3 | 8.3 | `void Kernel2<cutlass_80_tensorop_s1688gemm_256x64_16x4_nt_align4>(Params)` |
| 6 | `bn_bw_1C11_kernel_new` | 27.6 | 85.7 | 0.0 | 9.2 | 93.9 | `void bn_bw_1C11_kernel_new<float, float, float2, 32, 1, 1>(T2, T2, T2, T2, cudnnTensorStruct, const T1 *, cudnnTensorStruct, const T1 *, cudnnTensorStruct, T1 *, const T2 *, T2 *, T2 *, const T2 *, const T2 *, T2)` |
| 7 | `256x64_16x4_nn` | 22.7 | 83.7 | 22.7 | 3.1 | 8.3 | `void Kernel2<cutlass_80_tensorop_s1688gemm_256x64_16x4_nn_align4>(Params)` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

- [ ] `sol_<i>.png`
- [ ] `roofline_<i>.png`
- [ ] `pipes_<i>.png`
