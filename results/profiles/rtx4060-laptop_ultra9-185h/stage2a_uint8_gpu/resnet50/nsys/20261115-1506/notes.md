# stage2a_uint8_gpu · resnet50 · nsys · 2026-11-15 15:08

- machine: rtx4060-laptop_ultra9-185h
- commit: 38d1985 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool nsys`
- saw: The HtoD copy shrank from ~6.5 ms to ~1 ms (9.6 MB of uint8 instead of 38.5 MB of float32). It still runs on the side copy engine under `load`, overlapped with the forward; the step-boundary gap is ~1.3 ms. Otherwise the timeline and top kernels match 1b (kernels/step 676 → 679 for the on-GPU cast and normalise; step x 1.01, within noise)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2a_uint8_gpu` 117.8 (5 runs, cv 0.2%)
- previous:   `resnet50/stage1b_prefetch` 117.0 (5 runs, cv 0.7%)
- **step x 1.01** (+0.7%): within run-to-run noise (no measurable change)
- vs baseline: x 1.85

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1b_prefetch` (capture `20261114-214046`); this: `stage2a_uint8_gpu` (capture `20261115-1506`).

| metric | stage1b_prefetch | stage2a_uint8_gpu | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.3 | 99.4 | +0.1 pp |
| GPU utilisation (nsys analyze), % | 100.0 | 99.6 | -0.4 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 1.0 | x 1.00 |
| kernels per step | 676.0 | 679.0 | x 1.00 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 560.0 | 560.3 | x 1.00 |
| forward ms | 162.5 | 163.9 | x 1.01 |
| backward ms (step - fwd - opt - h2d) | 390.8 | 389.9 | x 1.00 |
| optimizer ms | 6.6 | 6.5 | x 0.98 |
| cuDNN convolutions ms | 353.8 | 356.6 | x 1.01 |
| cuDNN BatchNorm ms | 93.3 | 91.8 | x 0.98 |
| cuBLAS GEMMs ms | 20.9 | 21.2 | x 1.01 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 679 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.6 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 561 ms per step) |
| cudaStreamSynchronize per step | 1.0 |
| kernel launches per step | 678, ~12 us of CPU each |
| longest kernel queue wait | 569 ms |
| H2D per step | 9.6 MB in 1.0 ms |
| GPU time per step (projected) | 560 ms: fwd 164 ms, bwd ~390 ms (step - fwd - opt - h2d), opt 6 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 9 ms |
| cuDNN, not BatchNorm (convolutions) | 357 ms (64 %) |
| cuDNN BatchNorm | 92 ms (16 %) |
| cuBLAS (GEMMs) | 21 ms (4 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 10.0 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 8.8 | 20 | `void cudnn::detail::dgrad_engine<float, (int)512, (int)6, (int)5, (int)3, (int)3, (int)3, (bool)0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |
| 8.7 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 7.1 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 6.6 | 21 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1` |

## Screenshots

- [x] [`timeline_2steps.png`](timeline_2steps.png): two steps (~598 / 551 ms), GPU continuously busy, one `cudaStreamSynchronize` per step
- [x] [`memcpy_h2d.png`](memcpy_h2d.png) (stage view: the H2D line): Memcpy HtoD ~1 ms on Async Copy Engine 1, inside the NVTX `load` [9.3 ms], overlapping the first forward kernels
- [x] [`kernels_top10.png`](kernels_top10.png): same FP32 kernels as 1b (`wgrad_alg0_engine` 10.0 %, `dgrad_engine` 8.8 %)
