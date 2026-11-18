# stage3c_bf16 · resnet50 · ncu · 2026-11-18 17:47

- machine: rtx4060-laptop_ultra9-185h
- commit: dfd5858 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3c_bf16 -Tool ncu -Kernels 256x64_16x4_nt,bn_bw_1C11_kernel_new,256x64_16x4_nn,batch_norm_backward_kernel,nchwToNhwcKernel,vectorized_elementwise_kernel.*CUDAFunctor_add.*BFloat16,threshold_kernel_impl,xmma_wgrad_implicit_gemm,xmma_fprop_implicit_gemm,s16816gemm_bf16`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `256x64_16x4_nt` | n/a | n/a | n/a | n/a | n/a | `(no kernel matched)` |
| 2 | `bn_bw_1C11_kernel_new` | n/a | n/a | n/a | n/a | n/a | `(no kernel matched)` |
| 3 | `256x64_16x4_nn` | n/a | n/a | n/a | n/a | n/a | `(no kernel matched)` |
| 4 | `batch_norm_backward_kernel` | 70.4 | 42.2 | 0.0 | 16.7 | 93.6 | `void batch_norm_backward_kernel<BFloat16, float, float, int>(GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, const T1, 2, DefaultPtrTraits, T4>, IndexBoundsCheck<3, T4>, const T1, 3, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, const T1, 2, DefaultPtrTraits, T4>, IndexBoundsCheck<3, T4>, const T1, 3, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, T1, 2, DefaultPtrTraits, T4>, IndexBoundsCheck<3, T4>, T1, 3, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, T2, 0, DefaultPtrTraits, T4>, IndexBoundsCheck<1, T4>, T2, 1, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, T2, 0, DefaultPtrTraits, T4>, IndexBoundsCheck<1, T4>, T2, 1, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, const T2, 0, DefaultPtrTraits, T4>, IndexBoundsCheck<1, T4>, const T2, 1, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, const T2, 0, DefaultPtrTraits, T4>, IndexBoundsCheck<1, T4>, const T2, 1, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, const T2, 0, DefaultPtrTraits, T4>, IndexBoundsCheck<1, T4>, const T2, 1, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, const T3, 0, DefaultPtrTraits, T4>, IndexBoundsCheck<1, T4>, const T3, 1, DefaultPtrTraits, T4>, GenericPackedTensorAccessor<TensorAccessor<ArrayRef<long long>, const T3, 0, DefaultPtrTraits, T4>, IndexBoundsCheck<1, T4>, const T3, 1, DefaultPtrTraits, T4>, bool, T3)` |
| 5 | `nchwToNhwcKernel` | 50.4 | 84.6 | 0.0 | 16.5 | 89.4 | `void nchwToNhwcKernel<__nv_bfloat16, __nv_bfloat16, float, 0, 1, 0>(nchw2nhwc_params_t<T3>, const T1 *, T2 *)` |
| 6 | `vectorized_elementwise_kernel.*CUDAFunctor_add.*BFloat16` | 14.2 | 92.0 | 0.0 | 2.5 | 91.0 | `void vectorized_elementwise_kernel<4, CUDAFunctor_add<BFloat16>, array<char *, 3>, 0>(int, T2, T3)` |
| 7 | `threshold_kernel_impl` | 19.4 | 95.8 | 0.0 | 2.3 | 90.3 | `void vectorized_elementwise_kernel<4, BinaryFunctor<BFloat16, BFloat16, BFloat16, void unnamed>::threshold_kernel_impl<BFloat16>(TensorIteratorBase &, T1, T1)::[lambda(BFloat16, BFloat16) (instance 1)]>, array<char *, 3>, 0>(int, T2, T3)` |
| 8 | `xmma_wgrad_implicit_gemm` | 45.6 | 45.6 | 45.6 | 0.4 | 8.3 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x64x64_stage4_warpsize2x2x1_g1_tensor16x8x16_t1r1s1_execute_kernel__5x_cudnn` |
| 9 | `xmma_fprop_implicit_gemm` | 44.3 | 54.4 | 44.3 | 4.8 | 16.4 | `sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize128x32x32_stage4_warpsize4x1x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 10 | `s16816gemm_bf16` | 38.3 | 39.5 | 38.3 | 1.3 | 16.7 | `void Kernel2<cutlass_80_tensorop_bf16_s16816gemm_bf16_256x128_32x3_nn_align2>(Params)` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

- [ ] `sol_<i>.png`
- [ ] `roofline_<i>.png`
- [ ] `pipes_<i>.png`
