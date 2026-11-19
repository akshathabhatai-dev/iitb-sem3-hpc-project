# baseline · resnet50 · nsys · 2026-10-27 22:29

- commit: 4e5e36d (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage baseline -Tool nsys`
- saw: Each ~820 ms step starts with a ~272 ms `load` on the main thread. During it the kernel row is empty and SMs Active is 0 (`load_gap.png`); then ~547 ms of back-to-back FP32 kernels follow while the CPU sits in a long `cudaStreamSynchronize`. The top kernels are the FP32 cuDNN backward kernels `wgrad_alg0_engine` (10.0 %) and `dgrad_engine` (8.7 %)

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 676 |
| GPU busy (kernel time / profiled time) | 66 % |
| GPU utilisation (nsys analyze) | 67.4 % |
| GPU idle gaps >= 100 ms | 19, mean 273 ms |
| load share (CPU: load / step) | 33 % (load 272 ms of 820 ms per step) |
| cudaStreamSynchronize per step | 3.0 |
| kernel launches per step | 675, ~15 us of CPU each |
| longest kernel queue wait | 514 ms |
| H2D per step | 38.5 MB in 4.1 ms |
| GPU time per step (projected) | 547 ms: fwd 157 ms, bwd ~379 ms (step - fwd - opt - h2d), opt 6 ms, h2d 4 ms |
| cuDNN, not BatchNorm (convolutions) | 341 ms (62 %) |
| cuDNN BatchNorm | 91 ms (17 %) |
| cuBLAS (GEMMs) | 20 ms (4 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 10.0 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 8.7 | 20 | `void cudnn::detail::dgrad_engine<float, (int)512, (int)6, (int)5, (int)3, (int)3, (int)3, (bool)0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |
| 8.5 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 7.3 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 6.6 | 21 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1` |

## Screenshots

- [x] [`timeline_2steps.png`](timeline_2steps.png): two steps; a ~270 ms GPU-idle gap (`load`) before each ~547 ms burst of kernels; the CPU waits in `cudaStreamSynchronize` while the GPU works
- [x] [`load_gap.png`](load_gap.png): zoom into one `load` [273 ms]: no kernels, SMs Active 0, only sparse PCIe traffic
- [x] [`kernels_top10.png`](kernels_top10.png): CUDA GPU Kernel Summary: `wgrad_alg0_engine` 10.0 %, `dgrad_engine` 8.7 %, `scudnn_128x128_relu_small` 8.5 %, `CUDAFunctor_add` 7.3 %, all FP32
