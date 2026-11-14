# stage1a_workers · resnet50 · nsys · 2026-11-10 17:47

- commit: 158eb5a (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage1a_workers -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1a_workers` 113.3 (5 runs, cv 1.0%)
- previous:   `resnet50/baseline` 79.7 (5 runs, cv 2.9%)
- **step x 1.42** (+42.2%): measurable
- vs baseline: x 1.42

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261110-1126`); this: `stage1a_workers` (capture `20261110-1746`).

| metric | baseline | stage1a_workers | change |
|---|---|---|---|
| load share (CPU: load / step), % | 25.9 | 0.1 | -25.8 pp |
| GPU busy (kernel time / profiled time), % | 72.6 | 95.2 | +22.6 pp |
| GPU utilisation (nsys analyze), % | 74.4 | 97.9 | +23.5 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 3.0 | x 1.00 |
| kernels per step | 676.0 | 676.0 | x 1.00 |
| H2D MB per step | 38.5 | 38.5 | x 1.00 |
| GPU ms per step (projected) | 622.8 | 570.0 | x 0.92 |
| forward ms | 180.3 | 166.6 | x 0.92 |
| backward ms (step - fwd - opt - h2d) | 427.8 | 379.7 | x 0.89 |
| optimizer ms | 8.3 | 8.1 | x 0.97 |
| cuDNN convolutions ms | 354.4 | 295.5 | x 0.83 |
| cuDNN BatchNorm ms | 122.2 | 117.9 | x 0.96 |
| cuBLAS GEMMs ms | 21.0 | 17.1 | x 0.82 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage1a_workers -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 676 |
| GPU busy (kernel time / profiled time) | 95 % |
| GPU utilisation (nsys analyze) | 97.9 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 572 ms per step) |
| cudaStreamSynchronize per step | 3.0 |
| kernel launches per step | 676, ~12 us of CPU each |
| longest kernel queue wait | 542 ms |
| H2D per step | 38.5 MB in 15.5 ms |
| GPU time per step (projected) | 570 ms: fwd 167 ms, bwd ~380 ms (step - fwd - opt - h2d), opt 8 ms, h2d 16 ms |
| cuDNN, not BatchNorm (convolutions) | 296 ms (52 %) |
| cuDNN BatchNorm | 118 ms (21 %) |
| cuBLAS (GEMMs) | 17 ms (3 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 9.0 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.2 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 7.7 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 7.1 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 6.9 | 20 | `void cudnn::detail::dgrad_engine<float, (int)512, (int)6, (int)5, (int)3, (int)3, (int)3, (bool)0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
