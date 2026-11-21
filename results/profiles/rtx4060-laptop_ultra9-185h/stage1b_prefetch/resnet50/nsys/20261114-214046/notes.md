# stage1b_prefetch · resnet50 · nsys · 2026-11-14 21:42

- machine: rtx4060-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool nsys`
- saw: The H2D copy now overlaps compute. In `memcpy_h2d.png` the ~6.5 ms Memcpy HtoD on Async Copy Engine 1 starts in the step-boundary gap and keeps running while the next step's first kernels run (SMs Active back at ~100 %). The only GPU gap left is ~1.7 ms per step, the `loss.item()` round trip. One `cudaStreamSynchronize` per step instead of 3; GPU busy 89 → 99 %

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1b_prefetch` 117.0 (5 runs, cv 0.7%)
- previous:   `resnet50/stage1a_workers` 99.1 (5 runs, cv 7.2%)
- **step x 1.18** (+18.1%): measurable
- vs baseline: x 1.83

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1a_workers` (capture `20261114-1210`); this: `stage1b_prefetch` (capture `20261114-214046`).

| metric | stage1a_workers | stage1b_prefetch | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 89.3 | 99.3 | +10.0 pp |
| GPU utilisation (nsys analyze), % | 97.8 | 100.0 | +2.2 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 3.0 | 1.0 | x 0.33 |
| kernels per step | 676.0 | 676.0 | x 1.00 |
| H2D MB per step | 38.5 | 38.5 | x 1.00 |
| GPU ms per step (projected) | 599.2 | 560.0 | x 0.93 |
| forward ms | 156.0 | 162.5 | x 1.04 |
| backward ms (step - fwd - opt - h2d) | 385.4 | 390.8 | x 1.01 |
| optimizer ms | 6.5 | 6.6 | x 1.02 |
| cuDNN convolutions ms | 339.4 | 353.8 | x 1.04 |
| cuDNN BatchNorm ms | 91.2 | 93.3 | x 1.02 |
| cuBLAS GEMMs ms | 20.0 | 20.9 | x 1.05 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 676 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 100.0 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 561 ms per step) |
| cudaStreamSynchronize per step | 1.0 |
| kernel launches per step | 675, ~15 us of CPU each |
| longest kernel queue wait | 545 ms |
| H2D per step | 38.5 MB in 3.8 ms |
| GPU time per step (projected) | 560 ms: fwd 163 ms, bwd ~391 ms (step - fwd - opt - h2d), opt 7 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 4 ms |
| cuDNN, not BatchNorm (convolutions) | 354 ms (63 %) |
| cuDNN BatchNorm | 93 ms (17 %) |
| cuBLAS (GEMMs) | 21 ms (4 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 10.0 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 8.8 | 20 | `void cudnn::detail::dgrad_engine<float, (int)512, (int)6, (int)5, (int)3, (int)3, (int)3, (bool)0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |
| 8.5 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 7.2 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 6.6 | 21 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1` |

## Screenshots

- [x] [`timeline_2steps.png`](timeline_2steps.png): two ~590 ms steps with GPU Active / SMs Active continuous; only a thin line at each step boundary; one `cudaStreamSynchronize` per step
- [x] [`memcpy_h2d.png`](memcpy_h2d.png) (stage view: one step boundary): Memcpy HtoD on Async Copy Engine 1 under the NVTX `load` [6.4 ms], overlapping `fwd`'s first cuDNN kernels; GR Active gap ~1.7 ms
- [x] [`kernels_top10.png`](kernels_top10.png): unchanged FP32 kernels (`wgrad_alg0_engine` 10.0 %, `dgrad_engine` 8.8 %)
