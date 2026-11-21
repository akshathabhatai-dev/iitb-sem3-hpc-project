# stage1a_workers · resnet50 · nsys · 2026-11-14 12:12

- commit: 79b8243 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage1a_workers -Tool nsys`
- saw: The `load` gap is gone: `load` is now ~0.5 ms (`load_gap.png`), just picking up a batch the workers already decoded. What remains between steps is a ~50 ms synchronous pageable H2D copy: Memcpy HtoD on the default stream with SMs Active at 0, and `cudaMemcpy` then `cudaStreamSynchronize` on the CPU (`memcpy_h2d.png`). That copy is stage 1b's target. GPU busy 66 → 89 %; the kernels are unchanged

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 676 |
| GPU busy (kernel time / profiled time) | 89 % |
| GPU utilisation (nsys analyze) | 97.8 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 603 ms per step) |
| cudaStreamSynchronize per step | 3.0 |
| kernel launches per step | 675, ~12 us of CPU each |
| longest kernel queue wait | 518 ms |
| H2D per step | 38.5 MB in 51.1 ms |
| GPU time per step (projected) | 599 ms: fwd 156 ms, bwd ~385 ms (step - fwd - opt - h2d), opt 6 ms, h2d 51 ms |
| cuDNN, not BatchNorm (convolutions) | 339 ms (57 %) |
| cuDNN BatchNorm | 91 ms (15 %) |
| cuBLAS (GEMMs) | 20 ms (3 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 10.0 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 8.7 | 20 | `void cudnn::detail::dgrad_engine<float, (int)512, (int)6, (int)5, (int)3, (int)3, (int)3, (bool)0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |
| 8.4 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 7.3 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 6.6 | 21 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1` |

## Screenshots

- [x] [`timeline_2steps.png`](timeline_2steps.png): two ~600 ms steps; between them a ~55 ms Memcpy HtoD with the SMs idle, no `load` gap any more
- [x] [`load_gap.png`](load_gap.png) (stage view): one `load` range is 0.49 ms; nothing to see on the GPU
- [x] [`memcpy_h2d.png`](memcpy_h2d.png): GPU Active expanded: the copy runs on Async Copy Engine 1 while GR Active / SMs Active are 0, so copy and compute are serialised
- [x] [`kernels_top10.png`](kernels_top10.png): same as the baseline (`wgrad_alg0_engine` 10.0 %, `dgrad_engine` 8.7 %): 1a changes no kernel
