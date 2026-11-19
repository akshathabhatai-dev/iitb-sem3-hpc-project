# stage4b_compile · resnet50 · nsys · 2026-11-19 11:47

- machine: rtx4060-laptop_ultra9-185h
- commit: c7c5e7c (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- previous:   `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- **step x 1.07** (+7.3%): measurable
- vs baseline: x 5.52

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage4a_channels_last` (capture `20261119-0005`); this: `stage4b_compile` (capture `20261119-1146`).

| metric | stage4a_channels_last | stage4b_compile | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.3 | 0.3 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 98.8 | 98.6 | -0.2 pp |
| GPU utilisation (nsys analyze), % | 99.4 | 99.3 | -0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 894.0 | 742.0 | x 0.83 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 424.5 | 431.5 | x 1.02 |
| forward ms | 74.2 | 56.4 | x 0.76 |
| backward ms (step - fwd - opt - h2d) | 344.0 | 369.1 | x 1.07 |
| optimizer ms | 6.3 | 6.1 | x 0.97 |
| cuDNN convolutions ms | 89.9 | 94.8 | x 1.05 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 34.4 | 33.3 | x 0.97 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 742 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.3 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 174 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 145, ~146 us of CPU each |
| longest kernel queue wait | 282 ms |
| H2D per step | 9.6 MB in 1.0 ms |
| GPU time per step (projected) | 432 ms: fwd 56 ms, bwd ~369 ms (step - fwd - opt - h2d), opt 6 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 4 ms |
| cuDNN, not BatchNorm (convolutions) | 95 ms (22 %) |
| cuBLAS (GEMMs) | 33 ms (8 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 4.2 | 21 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn` |
| 3.3 | 11 | `sm80_xmma_dgrad_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize128x32x32_stage4_warpsize4x1x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 3.2 | 8 | `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_bf16_s16816dgrad_optimized_bf16_128x128_32x3_nhwc_align8>(T1::Params)` |
| 2.9 | 15 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nt` |
| 2.8 | 7 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x64x64_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
