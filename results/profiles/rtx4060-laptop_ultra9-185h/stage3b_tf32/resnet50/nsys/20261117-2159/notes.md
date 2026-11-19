# stage3b_tf32 · resnet50 · nsys · 2026-11-17 22:00

- machine: rtx4060-laptop_ultra9-185h
- commit: 4308db6 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool nsys`
- saw: Tensor Active now shows activity (green) during the convolution / GEMM stretches of every step, with gaps where the element-wise and BatchNorm kernels run. The GPU stays continuously busy and CPU steps are ~410 ms (3a: ~500 ms). Element-wise kernels now top this notes.md's kernel table: `CUDAFunctor_add` 8.9 %, threshold `BinaryFunctor` 7.8 %

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- previous:   `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- **step x 1.21** (+21.0%): measurable
- vs baseline: x 2.46

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage3a_nosync` (capture `20261116-1715`); this: `stage3b_tf32` (capture `20261117-2159`).

| metric | stage3a_nosync | stage3b_tf32 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.5 | 99.4 | -0.1 pp |
| GPU utilisation (nsys analyze), % | 99.7 | 99.7 | 0.0 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 716.0 | 711.0 | x 0.99 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 1,200.4 | 1,009.2 | x 0.84 |
| forward ms | 160.8 | 145.1 | x 0.90 |
| backward ms (step - fwd - opt - h2d) | 1,033.2 | 858.0 | x 0.83 |
| optimizer ms | 6.4 | 6.1 | x 0.95 |
| cuDNN convolutions ms | 301.8 | 227.8 | x 0.75 |
| cuDNN BatchNorm ms | 90.8 | 85.5 | x 0.94 |
| cuBLAS GEMMs ms | 23.2 | 91.7 | x 3.96 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 711 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.7 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 386 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 579, ~488 us of CPU each |
| longest kernel queue wait | 692 ms |
| H2D per step | 9.6 MB in 1.0 ms |
| GPU time per step (projected) | 1,009 ms: fwd 145 ms, bwd ~858 ms (step - fwd - opt - h2d), opt 6 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 4 ms |
| cuDNN, not BatchNorm (convolutions) | 228 ms (23 %) |
| cuDNN BatchNorm | 86 ms (8 %) |
| cuBLAS (GEMMs) | 92 ms (9 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 8.9 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 7.8 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 7.0 | 27 | `void cutlass::Kernel2<cutlass_80_tensorop_s1688gemm_256x64_16x4_nt_align4>(T1::Params)` |
| 6.6 | 11 | `void cudnn::bn_bw_1C11_kernel_new<float, float, float2, (int)128, (bool)1, (int)1>(T2, T2, T2, T2, cudnnTensorStruct, const T1 *, cudnnTensorStruct, const T1 *, cudnnTensorStruct, T1 *, const T2 *, T2 *, T2 *, const T2 *, const T2 *, T2)` |
| 5.8 | 21 | `void cutlass::Kernel2<cutlass_80_tensorop_s1688gemm_256x64_16x4_nn_align4>(T1::Params)` |

## Screenshots

- [x] [`timeline_2steps.png`](timeline_2steps.png) (also the stage view): GPU Metrics with Tensor Active (green bursts in fwd and bwd), SMs Active continuous, CUDA API only launches
- [ ] [`kernels_top10.png`](kernels_top10.png): **wrong report**: its CLI line reads `stage3a_nosync/.../stage_3a.sqlite`, so it shows 3a's FP32 kernels (`scudnn_128x64_stridedB_small` 9.3 %). Retake it from this capture's `raw/` report
