# stage2a_uint8_gpu · resnet50 · nsys · 2026-11-15 12:40

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2a_uint8_gpu` 117.6 (5 runs, cv 0.3%)
- previous:   `resnet50/stage1b_prefetch` 117.9 (5 runs, cv 0.1%)
- **step x 1.00** (-0.2%): within run-to-run noise (no measurable change) (updated 2026-11-21: 1b repeats 1 and 4 re-timed)
- vs baseline: x 1.48

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1b_prefetch` (capture `20261114-1600`); this: `stage2a_uint8_gpu` (capture `20261115-1234`).

| metric | stage1b_prefetch | stage2a_uint8_gpu | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.2 | 0.2 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.1 | 99.3 | +0.1 pp |
| GPU utilisation (nsys analyze), % | 100.3 | 99.6 | -0.7 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 1.0 | x 1.00 |
| kernels per step | 676.0 | 679.0 | x 1.00 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 560.4 | 553.6 | x 0.99 |
| forward ms | 170.3 | 170.0 | x 1.00 |
| backward ms (step - fwd - opt - h2d) | n/a | n/a | n/a |
| optimizer ms | 8.3 | 8.3 | x 1.00 |
| cuDNN convolutions ms | 300.0 | 293.1 | x 0.98 |
| cuDNN BatchNorm ms | 121.8 | 121.6 | x 1.00 |
| cuBLAS GEMMs ms | 17.4 | 17.0 | x 0.98 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 679 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.6 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 555 ms per step) |
| cudaStreamSynchronize per step | 1.0 |
| kernel launches per step | 679, ~15 us of CPU each |
| longest kernel queue wait | 538 ms |
| H2D per step | 9.6 MB in 1.5 ms |
| GPU time per step (projected) | 554 ms: fwd 170 ms, bwd ~n/a (step - fwd - opt - h2d), opt 8 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 293 ms (53 %) |
| cuDNN BatchNorm | 122 ms (22 %) |
| cuBLAS (GEMMs) | 17 ms (3 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 9.1 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.0 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 7.9 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 7.0 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 6.8 | 11 | `void cudnn::bn_bw_1C11_kernel_new<float, float, float2, (int)128, (bool)1, (int)1>(T2, T2, T2, T2, cudnnTensorStruct, const T1 *, cudnnTensorStruct, const T1 *, cudnnTensorStruct, T1 *, const T2 *, T2 *, T2 *, const T2 *, const T2 *, T2)` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
