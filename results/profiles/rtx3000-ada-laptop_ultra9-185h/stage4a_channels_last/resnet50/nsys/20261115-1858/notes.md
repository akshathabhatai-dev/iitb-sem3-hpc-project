# stage4a_channels_last · resnet50 · nsys · 2026-11-15 18:59

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage4a_channels_last -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4a_channels_last` 413.4 (5 runs, cv 0.3%)
- previous:   `resnet50/stage3c_bf16` 338.9 (5 runs, cv 0.6%)
- **step x 1.22** (+22.0%): measurable
- vs baseline: x 5.19

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage3c_bf16` (capture `20261115-1809`); this: `stage4a_channels_last` (capture `20261115-1858`).

| metric | stage3c_bf16 | stage4a_channels_last | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.4 | 0.5 | +0.1 pp |
| GPU busy (kernel time / profiled time), % | 98.3 | 98.1 | -0.2 pp |
| GPU utilisation (nsys analyze), % | 98.9 | 98.8 | -0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 959.0 | 900.0 | x 0.94 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 412.9 | 348.6 | x 0.84 |
| forward ms | 71.3 | 60.7 | x 0.85 |
| backward ms (step - fwd - opt - h2d) | n/a | n/a | n/a |
| optimizer ms | 6.4 | 6.5 | x 1.01 |
| cuDNN convolutions ms | 90.2 | 55.8 | x 0.62 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 28.3 | 20.7 | x 0.73 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4a_channels_last -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 900 |
| GPU busy (kernel time / profiled time) | 98 % |
| GPU utilisation (nsys analyze) | 98.8 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 1 % (load 1 ms of 157 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 820, ~123 us of CPU each |
| longest kernel queue wait | 206 ms |
| H2D per step | 9.6 MB in 0.8 ms |
| GPU time per step (projected) | 349 ms: fwd 61 ms, bwd ~n/a (step - fwd - opt - h2d), opt 6 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 56 ms (16 %) |
| cuBLAS (GEMMs) | 21 ms (6 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 11.4 | 32 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 10.5 | 53 | `void at::native::batch_norm_backward_elemt_channels_last_kernel<(int)4, c10::BFloat16, float, float>(const T2 *, const T2 *, const T3 *, const T3 *, const T4 *, const T3 *, const T3 *, T2 *, T3, int, int)` |
| 9.7 | 48 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, void at::native::<unnamed>::threshold_kernel_impl<c10::BFloat16>(at::TensorIteratorBase &, T1, T1)::[lambda(c10::BFloat16, c10::BFloat16) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.7 | 53 | `void at::native::batch_norm_backward_reduce_channels_last_kernel<(int)4, c10::BFloat16, float, float>(const T2 *, const T2 *, const T3 *, const T3 *, T3 *, T3 *, T4 *, T4 *, volatile T3 *, int *, int, int)` |
| 6.4 | 53 | `void at::native::batch_norm_transform_input_channels_last_kernel<c10::BFloat16, float, float, (int)4>(const T1 *, const T1 *, const T2 *, const T2 *, const T3 *, const T3 *, T1 *, int, int, bool)` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
