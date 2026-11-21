# stage3b_tf32 · resnet50 · nsys · 2026-11-15 17:43

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3b_tf32` 179.0 (5 runs, cv 2.2%)
- previous:   `resnet50/stage3a_nosync` 142.1 (5 runs, cv 3.7%)
- **step x 1.26** (+25.9%): measurable
- vs baseline: x 2.25

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage3a_nosync` (capture `20261115-1321`); this: `stage3b_tf32` (capture `20261115-1742`).

| metric | stage3a_nosync | stage3b_tf32 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.2 | 0.2 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.5 | 99.3 | -0.2 pp |
| GPU utilisation (nsys analyze), % | 99.8 | 99.7 | -0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 717.0 | 733.0 | x 1.02 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 1,127.5 | 937.3 | x 0.83 |
| forward ms | 153.8 | 133.5 | x 0.87 |
| backward ms (step - fwd - opt - h2d) | n/a | n/a | n/a |
| optimizer ms | 7.0 | 6.9 | x 0.98 |
| cuDNN convolutions ms | 251.9 | 168.7 | x 0.67 |
| cuDNN BatchNorm ms | 103.8 | 102.6 | x 0.99 |
| cuBLAS GEMMs ms | 15.9 | 58.6 | x 3.68 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 733 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.7 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 362 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 612, ~459 us of CPU each |
| longest kernel queue wait | 750 ms |
| H2D per step | 9.6 MB in 1.0 ms |
| GPU time per step (projected) | 937 ms: fwd 134 ms, bwd ~n/a (step - fwd - opt - h2d), opt 7 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 169 ms (18 %) |
| cuDNN BatchNorm | 103 ms (11 %) |
| cuBLAS (GEMMs) | 59 ms (6 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 11.0 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 9.7 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.2 | 11 | `void cudnn::bn_bw_1C11_kernel_new<float, float, float2, (int)128, (bool)1, (int)1>(T2, T2, T2, T2, cudnnTensorStruct, const T1 *, cudnnTensorStruct, const T1 *, cudnnTensorStruct, T1 *, const T2 *, T2 *, T2 *, const T2 *, const T2 *, T2)` |
| 7.9 | 146 | `void cudnn::engines_precompiled::nchwToNhwcKernel<float, float, float, (bool)0, (bool)1, (cudnnKernelDataType_t)2>(cudnn::engines_precompiled::nchw2nhwc_params_t<T3>, const T1 *, T2 *)` |
| 6.8 | 32 | `void cudnn::bn_bw_1C11_kernel_new<float, float, float2, (int)32, (bool)1, (int)1>(T2, T2, T2, T2, cudnnTensorStruct, const T1 *, cudnnTensorStruct, const T1 *, cudnnTensorStruct, T1 *, const T2 *, T2 *, T2 *, const T2 *, const T2 *, T2)` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
