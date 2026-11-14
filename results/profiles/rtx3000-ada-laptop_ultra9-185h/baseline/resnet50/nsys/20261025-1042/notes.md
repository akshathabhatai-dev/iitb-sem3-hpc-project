# baseline · resnet50 · nsys · 2026-10-25 10:44

- commit: 304a3bd (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage baseline -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 676 |
| GPU busy (kernel time / profiled time) | 70 % |
| GPU utilisation (nsys analyze) | 71.8 % |
| GPU idle gaps >= 100 ms | 19, mean 251 ms |
| load share (CPU: load / step) | 29 % (load 251 ms of 873 ms per step) |
| cudaStreamSynchronize per step | 3.0 |
| kernel launches per step | 676, ~16 us of CPU each |
| longest kernel queue wait | 580 ms |
| H2D per step | 38.5 MB in 6.3 ms |
| GPU time per step (projected) | 621 ms: fwd 180 ms, bwd ~427 ms (step - fwd - opt - h2d), opt 8 ms, h2d 6 ms |
| cuDNN, not BatchNorm (convolutions) | 353 ms (57 %) |
| cuDNN BatchNorm | 122 ms (20 %) |
| cuBLAS (GEMMs) | 21 ms (3 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 8.8 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 8.2 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.1 | 20 | `void cudnn::detail::dgrad_engine<float, (int)512, (int)6, (int)5, (int)3, (int)3, (int)3, (bool)0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |
| 7.4 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 7.1 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
