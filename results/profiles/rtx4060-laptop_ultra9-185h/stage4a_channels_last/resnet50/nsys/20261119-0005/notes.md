# stage4a_channels_last · resnet50 · nsys · 2026-11-19 00:06

- machine: rtx4060-laptop_ultra9-185h
- commit: 0bbdef1 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage4a_channels_last -Tool nsys`
- saw: `nchwToNhwcKernel` has disappeared from the kernel summary (7.8 %, 154 per step in 3c): the convolutions are NHWC xmma / cutlass kernels and BatchNorm uses the `_channels_last` kernels. Kernels/step 955 → 894. BF16 `CUDAFunctor_add` (9.2 %) and `batch_norm_backward_elemt_channels_last` (8.4 %) now lead

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- previous:   `resnet50/stage3c_bf16` 274.9 (5 runs, cv 0.2%)
- **step x 1.19** (+19.5%): measurable
- vs baseline: x 5.15

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage3c_bf16` (capture `20261118-1446`); this: `stage4a_channels_last` (capture `20261119-0005`).

| metric | stage3c_bf16 | stage4a_channels_last | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.2 | 0.3 | +0.1 pp |
| GPU busy (kernel time / profiled time), % | 98.7 | 98.8 | 0.0 pp |
| GPU utilisation (nsys analyze), % | 98.8 | 99.4 | +0.6 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 955.0 | 894.0 | x 0.94 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 488.4 | 424.5 | x 0.87 |
| forward ms | 88.6 | 74.2 | x 0.84 |
| backward ms (step - fwd - opt - h2d) | 393.7 | 344.0 | x 0.87 |
| optimizer ms | 6.2 | 6.3 | x 1.01 |
| cuDNN convolutions ms | 126.8 | 89.9 | x 0.71 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 40.0 | 34.4 | x 0.86 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4a_channels_last -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 894 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.4 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 188 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 822, ~171 us of CPU each |
| longest kernel queue wait | 256 ms |
| H2D per step | 9.6 MB in 0.9 ms |
| GPU time per step (projected) | 424 ms: fwd 74 ms, bwd ~344 ms (step - fwd - opt - h2d), opt 6 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 4 ms |
| cuDNN, not BatchNorm (convolutions) | 90 ms (21 %) |
| cuBLAS (GEMMs) | 34 ms (8 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 9.2 | 32 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.4 | 53 | `void at::native::batch_norm_backward_elemt_channels_last_kernel<(int)4, c10::BFloat16, float, float>(const T2 *, const T2 *, const T3 *, const T3 *, const T4 *, const T3 *, const T3 *, T2 *, T3, int, int)` |
| 7.7 | 48 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, void at::native::<unnamed>::threshold_kernel_impl<c10::BFloat16>(at::TensorIteratorBase &, T1, T1)::[lambda(c10::BFloat16, c10::BFloat16) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 7.0 | 53 | `void at::native::batch_norm_backward_reduce_channels_last_kernel<(int)4, c10::BFloat16, float, float>(const T2 *, const T2 *, const T3 *, const T3 *, T3 *, T3 *, T4 *, T4 *, volatile T3 *, int *, int, int)` |
| 5.4 | 53 | `void at::native::batch_norm_collect_statistics_channels_last_kernel<at::native::Var, c10::BFloat16, float, (int)4>(const T2 *, T3 *, T3 *, volatile T3 *, int *, int, int, T3)` |

## Screenshots

- [ ] `timeline_2steps.png`: not taken
- [x] [`top_kernels.png`](top_kernels.png) (stage view): Kernels row expanded per kernel group over ~1.5 steps, plus the summary: no `nchwToNhwc` group
- [x] [`kernels.png`](kernels.png) (kernel summary, ~35 rows): `CUDAFunctor_add<BFloat16>` 9.2 %, `batch_norm_backward_elemt_channels_last` 8.4 %, `BinaryFunctor` 7.7 %, `batch_norm_backward_reduce_channels_last` 7.0 %; no `nchwToNhwc` / `nhwcToNchw` row
