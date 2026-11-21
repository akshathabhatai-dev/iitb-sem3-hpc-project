# stage2b_shards · resnet50 · nsys · 2026-11-15 20:16

- machine: rtx4060-laptop_ultra9-185h
- commit: 49a48d6 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage2b_shards -Tool nsys`
- saw: Same timeline as 2a: load ~1 ms, GPU continuously busy. The shard change is invisible with a warm cache because loading happens in the workers and was already hidden behind compute

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- previous:   `resnet50/stage2a_uint8_gpu` 117.8 (5 runs, cv 0.2%)
- **step x 1.00** (+0.1%): within run-to-run noise (no measurable change)
- vs baseline: x 1.85

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage2a_uint8_gpu` (capture `20261115-1506`); this: `stage2b_shards` (capture `20261115-2015`).

| metric | stage2a_uint8_gpu | stage2b_shards | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.4 | 99.4 | 0.0 pp |
| GPU utilisation (nsys analyze), % | 99.6 | 99.6 | 0.0 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 1.0 | x 1.00 |
| kernels per step | 679.0 | 679.0 | x 1.00 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 560.3 | 558.1 | x 1.00 |
| forward ms | 163.9 | 162.6 | x 0.99 |
| backward ms (step - fwd - opt - h2d) | 389.9 | 388.9 | x 1.00 |
| optimizer ms | 6.5 | 6.6 | x 1.02 |
| cuDNN convolutions ms | 356.6 | 352.2 | x 0.99 |
| cuDNN BatchNorm ms | 91.8 | 92.8 | x 1.01 |
| cuBLAS GEMMs ms | 21.2 | 20.8 | x 0.98 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage2b_shards -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 679 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.6 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 559 ms per step) |
| cudaStreamSynchronize per step | 1.0 |
| kernel launches per step | 678, ~13 us of CPU each |
| longest kernel queue wait | 563 ms |
| H2D per step | 9.6 MB in 1.0 ms |
| GPU time per step (projected) | 558 ms: fwd 163 ms, bwd ~389 ms (step - fwd - opt - h2d), opt 7 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 9 ms |
| cuDNN, not BatchNorm (convolutions) | 352 ms (63 %) |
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

- [x] [`timeline_2steps.png`](timeline_2steps.png): two ~555 ms steps, GPU continuously busy, same picture as 2a
- [x] [`memcpy_h2d.png`](memcpy_h2d.png) (stage view): Memcpy HtoD ~0.9 ms on Async Copy Engine 1, overlapping the first forward kernels; boundary gap ~1.2 ms
- [x] [`kernels_top10.png`](kernels_top10.png): same FP32 kernels as 2a (`wgrad_alg0_engine` 10.0 %, `dgrad_engine` 8.8 %)
- [ ] cold-cache view: the shard change shows only cold; see `../../cold/20261115-2020`
