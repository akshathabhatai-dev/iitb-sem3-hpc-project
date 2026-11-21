# stage3a_nosync · resnet50 · nsys · 2026-11-16 17:16

- machine: rtx4060-laptop_ultra9-185h
- commit: 152f2cd (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool nsys`
- saw: The per-step `cudaStreamSynchronize` is gone: the CUDA API row is a run of short launch calls, and the CPU's `step` ranges (~220–520 ms) no longer line up with the GPU-projected ones (0.5–1.26 s, overlapping), so the CPU runs ahead and the kernel row has no gaps. `cudnn_benchmark` changed the kernels: FP32 `scudnn_128x64_stridedB_small` (9.3 %) now leads, `wgrad_alg0_engine` / `dgrad_engine` fell to 3.5 % each, and `wgrad_alg1_engine`, split-K and Winograd kernels appear (kernels/step 679 → 716). Tensor Active is still 0 (FP32)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- previous:   `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- **step x 1.10** (+10.1%): measurable
- vs baseline: x 2.03

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage2b_shards` (capture `20261115-2015`); this: `stage3a_nosync` (capture `20261116-1715`).

| metric | stage2b_shards | stage3a_nosync | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.4 | 99.5 | +0.1 pp |
| GPU utilisation (nsys analyze), % | 99.6 | 99.7 | +0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 0.0 | x 0.00 |
| kernels per step | 679.0 | 716.0 | x 1.05 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 558.1 | 1,200.4 | x 2.15 |
| forward ms | 162.6 | 160.8 | x 0.99 |
| backward ms (step - fwd - opt - h2d) | 388.9 | 1,033.2 | x 2.66 |
| optimizer ms | 6.6 | 6.4 | x 0.97 |
| cuDNN convolutions ms | 352.2 | 301.8 | x 0.86 |
| cuDNN BatchNorm ms | 92.8 | 90.8 | x 0.98 |
| cuBLAS GEMMs ms | 20.8 | 23.2 | x 1.12 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 716 |
| GPU busy (kernel time / profiled time) | 100 % |
| GPU utilisation (nsys analyze) | 99.7 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 465 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 715, ~578 us of CPU each |
| longest kernel queue wait | 777 ms |
| H2D per step | 9.6 MB in 0.9 ms |
| GPU time per step (projected) | 1,200 ms: fwd 161 ms, bwd ~1,033 ms (step - fwd - opt - h2d), opt 6 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 4 ms |
| cuDNN, not BatchNorm (convolutions) | 302 ms (25 %) |
| cuDNN BatchNorm | 91 ms (8 %) |
| cuBLAS (GEMMs) | 23 ms (2 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 9.3 | 32 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1` |
| 7.8 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 6.7 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 5.8 | 11 | `void cudnn::bn_bw_1C11_kernel_new<float, float, float2, (int)128, (bool)1, (int)1>(T2, T2, T2, T2, cudnnTensorStruct, const T1 *, cudnnTensorStruct, const T1 *, cudnnTensorStruct, T1 *, const T2 *, T2 *, T2 *, const T2 *, const T2 *, T2)` |
| 5.6 | 17 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |

## Screenshots

- [x] [`timeline_2steps.png`](timeline_2steps.png): GPU busy end to end; CPU NVTX steps ~500 ms while the GPU-projected steps stretch to ~1.2 s (they overlap earlier steps' kernels); no long sync bars in CUDA API
- [x] [`timeline_2steps_tensor_active.png`](timeline_2steps_tensor_active.png) (stage view): the same zoom with SM Issue and Tensor Active rows: Tensor Active 0 % throughout
- [x] [`kernels_top10.png`](kernels_top10.png): `scudnn_128x64_stridedB_small` 9.3 %, `CUDAFunctor_add` 7.8 %, threshold `BinaryFunctor` 6.7 %, `bn_bw_1C11_kernel_new` 5.8 %
- [x] [`kernels_top20.png`](kernels_top20.png): the next rows: `wgrad_alg1_engine` 5.0 %, `splitK_interior` 3.9 %, `wgrad_alg0_engine` / `dgrad_engine` 3.5 % each, `sgemm_128x128_nt` 3.1 %, `winograd` 2.4 %
