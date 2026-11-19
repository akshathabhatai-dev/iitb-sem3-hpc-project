# stage4b_compile · resnet50 · nsys · 2026-11-19 15:36

- machine: rtx4060-laptop_ultra9-185h
- commit: e72cd72 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool nsys -WarmupS 120`
- saw: `torch.compile`'s `triton_` fused kernels now appear (`triton_red_fused__native_batch_norm_legit_functional` 2.3 % / 2.1 %, `triton_poi_fused_add_max_pool2d_with_indices` 1.9 %, `triton_poi_fused__native_batch_norm` 1.7 %). They replace the eager `CUDAFunctor_add`, `BinaryFunctor` and BatchNorm kernels that led 4a, so the table is now topped by tensor-core GEMM / conv kernels (`ampere_bf16_s1688gemm` 4.2 %, xmma fprop 3.9 %, wgrad 3.8 %). Kernels/step 894 → 753. The optimizer still shows as one `multi_tensor_apply` block per step (3.3 %)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- previous:   `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- **step x 1.07** (+7.3%): measurable
- vs baseline: x 5.52

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage4a_channels_last` (capture `20261119-0005`); this: `stage4b_compile` (capture `20261119-1534`).

| metric | stage4a_channels_last | stage4b_compile | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.3 | 0.4 | +0.1 pp |
| GPU busy (kernel time / profiled time), % | 98.8 | 98.6 | -0.2 pp |
| GPU utilisation (nsys analyze), % | 99.4 | 99.3 | -0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 894.0 | 753.0 | x 0.84 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 424.5 | 427.0 | x 1.01 |
| forward ms | 74.2 | 55.8 | x 0.75 |
| backward ms (step - fwd - opt - h2d) | 344.0 | 365.1 | x 1.06 |
| optimizer ms | 6.3 | 6.1 | x 0.97 |
| cuDNN convolutions ms | 89.9 | 94.1 | x 1.05 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 34.4 | 37.2 | x 1.08 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 753 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.3 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 174 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 154, ~112 us of CPU each |
| longest kernel queue wait | 281 ms |
| H2D per step | 9.6 MB in 0.9 ms |
| GPU time per step (projected) | 427 ms: fwd 56 ms, bwd ~365 ms (step - fwd - opt - h2d), opt 6 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 4 ms |
| cuDNN, not BatchNorm (convolutions) | 94 ms (22 %) |
| cuBLAS (GEMMs) | 37 ms (9 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 4.2 | 21 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn` |
| 3.9 | 10 | `sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x64x64_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 3.8 | 9 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize128x64x32_stage5_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 3.4 | 18 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nt` |
| 2.8 | 7 | `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_bf16_s16816dgrad_optimized_bf16_128x128_32x3_nhwc_align8>(T1::Params)` |

## Screenshots

- [ ] `timeline_2steps.png`: not taken
- [x] [`kernels.png`](kernels.png) (stage view and kernel summary): Kernels row per group over ~3 steps (the `multi_tensor_apply` optimizer block once per step) and the CUDA GPU Kernel Summary with the `triton_` rows
