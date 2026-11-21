# stage1b_prefetch · resnet50 · nsys · 2026-11-14 16:02

- commit: 2142dab (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1b_prefetch` 117.9 (5 runs, cv 0.1%)
- previous:   `resnet50/stage1a_workers` 113.3 (5 runs, cv 1.0%)
- **step x 1.04** (+4.0%): measurable (updated 2026-11-21: 1b repeats 1 and 4 re-timed)
- vs baseline: x 1.48

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1a_workers` (capture `20261114-1210`); this: `stage1b_prefetch` (capture `20261114-1600`).

| metric | stage1a_workers | stage1b_prefetch | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.2 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 89.3 | 99.1 | +9.9 pp |
| GPU utilisation (nsys analyze), % | 97.8 | 100.3 | +2.5 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 3.0 | 1.0 | x 0.33 |
| kernels per step | 676.0 | 676.0 | x 1.00 |
| H2D MB per step | 38.5 | 38.5 | x 1.00 |
| GPU ms per step (projected) | 599.2 | 560.4 | x 0.94 |
| forward ms | 156.0 | 170.3 | x 1.09 |
| backward ms (step - fwd - opt - h2d) | 385.4 | n/a | n/a |
| optimizer ms | 6.5 | 8.3 | x 1.28 |
| cuDNN convolutions ms | 339.4 | 300.0 | x 0.88 |
| cuDNN BatchNorm ms | 91.2 | 121.8 | x 1.34 |
| cuBLAS GEMMs ms | 20.0 | 17.4 | x 0.87 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 676 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 100.3 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 562 ms per step) |
| cudaStreamSynchronize per step | 1.0 |
| kernel launches per step | 676, ~17 us of CPU each |
| longest kernel queue wait | 564 ms |
| H2D per step | 38.5 MB in 6.0 ms |
| GPU time per step (projected) | 560 ms: fwd 170 ms, bwd ~n/a (step - fwd - opt - h2d), opt 8 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 300 ms (54 %) |
| cuDNN BatchNorm | 122 ms (22 %) |
| cuBLAS (GEMMs) | 17 ms (3 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 9.0 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.1 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 7.8 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 7.0 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 6.9 | 20 | `void cudnn::detail::dgrad_engine<float, (int)512, (int)6, (int)5, (int)3, (int)3, (int)3, (bool)0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
