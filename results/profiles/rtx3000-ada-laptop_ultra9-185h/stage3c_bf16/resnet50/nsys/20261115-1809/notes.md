# stage3c_bf16 · resnet50 · nsys · 2026-11-15 18:11

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3c_bf16 -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3c_bf16` 338.9 (5 runs, cv 0.6%)
- previous:   `resnet50/stage3b_tf32` 179.0 (5 runs, cv 2.2%)
- **step x 1.89** (+89.4%): measurable
- vs baseline: x 4.25

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage3b_tf32` (capture `20261115-1742`); this: `stage3c_bf16` (capture `20261115-1809`).

| metric | stage3b_tf32 | stage3c_bf16 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.2 | 0.4 | +0.2 pp |
| GPU busy (kernel time / profiled time), % | 99.3 | 98.3 | -1.0 pp |
| GPU utilisation (nsys analyze), % | 99.7 | 98.9 | -0.8 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 733.0 | 959.0 | x 1.31 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 937.3 | 412.9 | x 0.44 |
| forward ms | 133.5 | 71.3 | x 0.53 |
| backward ms (step - fwd - opt - h2d) | n/a | n/a | n/a |
| optimizer ms | 6.9 | 6.4 | x 0.92 |
| cuDNN convolutions ms | 168.7 | 90.2 | x 0.53 |
| cuDNN BatchNorm ms | 102.6 | 0.0 | x 0.00 |
| cuBLAS GEMMs ms | 58.6 | 28.3 | x 0.48 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3c_bf16 -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 959 |
| GPU busy (kernel time / profiled time) | 98 % |
| GPU utilisation (nsys analyze) | 98.9 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 192 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 832, ~154 us of CPU each |
| longest kernel queue wait | 244 ms |
| H2D per step | 9.6 MB in 0.8 ms |
| GPU time per step (projected) | 413 ms: fwd 71 ms, bwd ~n/a (step - fwd - opt - h2d), opt 6 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 90 ms (22 %) |
| cuBLAS (GEMMs) | 28 ms (7 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 15.5 | 53 | `void at::native::batch_norm_backward_kernel<c10::BFloat16, float, float, int>(torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T1, (unsigned long long)2, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)3, T4>, const T1, (unsigned long long)3, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T1, (unsigned long long)2, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)3, T4>, const T1, (unsigned long long)3, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, T1, (unsigned long long)2, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)3, T4>, T1, (unsigned long long)3, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, T2, (unsigned long long)0, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)1, T4>, T2, (unsigned long long)1, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, T2, (unsigned long long)0, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)1, T4>, T2, (unsigned long long)1, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T2, (unsigned long long)0, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)1, T4>, const T2, (unsigned long long)1, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T2, (unsigned long long)0, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)1, T4>, const T2, (unsigned long long)1, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T2, (unsigned long long)0, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)1, T4>, const T2, (unsigned long long)1, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T3, (unsigned long long)0, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)1, T4>, const T3, (unsigned long long)1, torch::headeronly::DefaultPtrTraits, T4>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T3, (unsigned long long)0, torch::headeronly::DefaultPtrTraits, T4>, at::detail::IndexBoundsCheck<(unsigned long long)1, T4>, const T3, (unsigned long long)1, torch::headeronly::DefaultPtrTraits, T4>, bool, T3)` |
| 10.3 | 158 | `void cudnn::engines_precompiled::nchwToNhwcKernel<__nv_bfloat16, __nv_bfloat16, float, (bool)0, (bool)1, (cudnnKernelDataType_t)0>(cudnn::engines_precompiled::nchw2nhwc_params_t<T3>, const T1 *, T2 *)` |
| 9.5 | 32 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.3 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, void at::native::<unnamed>::threshold_kernel_impl<c10::BFloat16>(at::TensorIteratorBase &, T1, T1)::[lambda(c10::BFloat16, c10::BFloat16) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 5.7 | 53 | `void at::native::batch_norm_transform_input_kernel<c10::BFloat16, float, float, (bool)1, int>(torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T1, (unsigned long long)2, torch::headeronly::RestrictPtrTraits, T5>, at::detail::IndexBoundsCheck<(unsigned long long)3, T5>, const T1, (unsigned long long)3, torch::headeronly::RestrictPtrTraits, T5>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, T1, (unsigned long long)2, torch::headeronly::RestrictPtrTraits, T5>, at::detail::IndexBoundsCheck<(unsigned long long)3, T5>, T1, (unsigned long long)3, torch::headeronly::RestrictPtrTraits, T5>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, std::conditional<T4, T3, T2>::type, (unsigned long long)0, torch::headeronly::RestrictPtrTraits, T5>, at::detail::IndexBoundsCheck<(unsigned long long)1, T5>, std::conditional<T4, T3, T2>::type, (unsigned long long)1, torch::headeronly::RestrictPtrTraits, T5>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, std::conditional<T4, T3, T2>::type, (unsigned long long)0, torch::headeronly::RestrictPtrTraits, T5>, at::detail::IndexBoundsCheck<(unsigned long long)1, T5>, std::conditional<T4, T3, T2>::type, (unsigned long long)1, torch::headeronly::RestrictPtrTraits, T5>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T2, (unsigned long long)0, torch::headeronly::RestrictPtrTraits, T5>, at::detail::IndexBoundsCheck<(unsigned long long)1, T5>, const T2, (unsigned long long)1, torch::headeronly::RestrictPtrTraits, T5>, torch::headeronly::detail::GenericPackedTensorAccessor<torch::headeronly::detail::TensorAccessor<c10::ArrayRef<long long>, const T2, (unsigned long long)0, torch::headeronly::RestrictPtrTraits, T5>, at::detail::IndexBoundsCheck<(unsigned long long)1, T5>, const T2, (unsigned long long)1, torch::headeronly::RestrictPtrTraits, T5>, T3)` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
