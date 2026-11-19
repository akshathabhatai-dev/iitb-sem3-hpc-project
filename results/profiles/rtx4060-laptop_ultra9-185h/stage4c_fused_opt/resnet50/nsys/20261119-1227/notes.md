# stage4c_fused_opt · resnet50 · nsys · 2026-11-19 12:28

- machine: rtx4060-laptop_ultra9-185h
- commit: c7c5e7c (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4c_fused_opt` 358.0 (5 runs, cv 0.2%)
- previous:   `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- **step x 1.02** (+1.6%): within run-to-run noise (no measurable change)
- vs baseline: x 5.61

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage4b_compile` (capture `20261119-1146`); this: `stage4c_fused_opt` (capture `20261119-1227`).

| metric | stage4b_compile | stage4c_fused_opt | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.3 | 0.4 | +0.1 pp |
| GPU busy (kernel time / profiled time), % | 98.6 | 98.5 | -0.1 pp |
| GPU utilisation (nsys analyze), % | 99.3 | 99.3 | 0.0 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 742.0 | 746.0 | x 1.01 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 431.5 | 419.1 | x 0.97 |
| forward ms | 56.4 | 56.3 | x 1.00 |
| backward ms (step - fwd - opt - h2d) | 369.1 | 360.5 | x 0.98 |
| optimizer ms | 6.1 | 2.2 | x 0.37 |
| cuDNN convolutions ms | 94.8 | 94.1 | x 0.99 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 33.3 | 35.1 | x 1.05 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 746 |
| GPU busy (kernel time / profiled time) | 99 % |
| GPU utilisation (nsys analyze) | 99.3 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 170 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 139, ~160 us of CPU each |
| longest kernel queue wait | 278 ms |
| H2D per step | 9.6 MB in 0.9 ms |
| GPU time per step (projected) | 419 ms: fwd 56 ms, bwd ~361 ms (step - fwd - opt - h2d), opt 2 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 4 ms |
| cuDNN, not BatchNorm (convolutions) | 94 ms (22 %) |
| cuBLAS (GEMMs) | 35 ms (8 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 4.4 | 11 | `sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x64x64_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 4.3 | 10 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize128x64x32_stage5_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 4.3 | 21 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn` |
| 3.3 | 4 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x32x64_stage5_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 2.9 | 15 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nt` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
