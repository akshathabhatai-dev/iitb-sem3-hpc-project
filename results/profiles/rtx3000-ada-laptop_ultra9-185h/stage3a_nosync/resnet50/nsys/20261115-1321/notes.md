# stage3a_nosync · resnet50 · nsys · 2026-11-15 13:22

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3a_nosync` 142.1 (5 runs, cv 3.7%)
- previous:   `resnet50/stage2b_shards` 117.5 (5 runs, cv 0.1%)
- **step x 1.21** (+21.0%): measurable
- vs baseline: x 1.78

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage2a_uint8_gpu` (capture `20261115-1234`); this: `stage3a_nosync` (capture `20261115-1321`).

| metric | stage2a_uint8_gpu | stage3a_nosync | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.2 | 0.2 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.3 | 99.5 | +0.3 pp |
| GPU utilisation (nsys analyze), % | 99.6 | 99.8 | +0.2 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 0.0 | x 0.00 |
| kernels per step | 679.0 | 717.0 | x 1.06 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 553.6 | 1,127.5 | x 2.04 |
| forward ms | 170.0 | 153.8 | x 0.90 |
| backward ms (step - fwd - opt - h2d) | n/a | n/a | n/a |
| optimizer ms | 8.3 | 7.0 | x 0.85 |
| cuDNN convolutions ms | 293.1 | 251.9 | x 0.86 |
| cuDNN BatchNorm ms | 121.6 | 103.8 | x 0.85 |
| cuBLAS GEMMs ms | 17.0 | 15.9 | x 0.94 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 717 |
| GPU busy (kernel time / profiled time) | 100 % |
| GPU utilisation (nsys analyze) | 99.8 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 441 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 717, ~544 us of CPU each |
| longest kernel queue wait | 820 ms |
| H2D per step | 9.6 MB in 1.0 ms |
| GPU time per step (projected) | 1,128 ms: fwd 154 ms, bwd ~n/a (step - fwd - opt - h2d), opt 7 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 252 ms (22 %) |
| cuDNN BatchNorm | 104 ms (9 %) |
| cuBLAS (GEMMs) | 16 ms (1 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 9.1 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 7.9 | 27 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1` |
| 7.9 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 6.8 | 11 | `void cudnn::bn_bw_1C11_kernel_new<float, float, float2, (int)128, (bool)1, (int)1>(T2, T2, T2, T2, cudnnTensorStruct, const T1 *, cudnnTensorStruct, const T1 *, cudnnTensorStruct, T1 *, const T2 *, T2 *, T2 *, const T2 *, const T2 *, T2)` |
| 6.6 | 14 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_splitK_interior_nn_v1` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
