# stage3b_tf32 · resnet50 · ncu · 2026-11-18 17:40

- machine: rtx4060-laptop_ultra9-185h
- commit: dfd5858 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool ncu -Kernels vectorized_elementwise_kernel.*CUDAFunctor_add,xmma_wgrad_implicit_gemm,xmma_fprop_implicit_gemm,threshold_kernel_impl,nchwToNhwcKernel`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `vectorized_elementwise_kernel.*CUDAFunctor_add` | 6.0 | 91.8 | 0.0 | 1.0 | 83.9 | `void vectorized_elementwise_kernel<4, CUDAFunctor_add<float>, array<char *, 3>, 0>(int, T2, T3)` |
| 2 | `xmma_wgrad_implicit_gemm` | 37.9 | 21.9 | 37.9 | 4.7 | 8.3 | `sm80_xmma_wgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize128x128x16_stage4_warpsize2x2x1_g1_tensor16x8x8_execute_kernel__5x_cudnn` |
| 3 | `xmma_fprop_implicit_gemm` | 47.0 | 30.5 | 47.0 | 0.6 | 16.2 | `sm86_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nchw_tilesize128x128x16_stage3_warpsize2x2x1_g1_tensor16x8x8_alignc4_execute_kernel__5x_cudnn` |
| 4 | `threshold_kernel_impl` | 8.6 | 95.6 | 0.0 | 1.0 | 82.9 | `void vectorized_elementwise_kernel<4, BinaryFunctor<float, float, float, void unnamed>::threshold_kernel_impl<float>(TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, array<char *, 3>, 0>(int, T2, T3)` |
| 5 | `nchwToNhwcKernel` | 21.8 | 91.7 | 0.0 | 7.6 | 95.0 | `void nchwToNhwcKernel<float, float, float, 0, 1, 2>(nchw2nhwc_params_t<T3>, const T1 *, T2 *)` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

- [ ] `sol_<i>.png`
- [ ] `roofline_<i>.png`
- [ ] `pipes_<i>.png`
