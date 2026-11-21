# stage4c_fused_opt · resnet50 · nsys · 2026-11-17 06:00

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4c_fused_opt` 434.6 (5 runs, cv 0.1%)
- previous:   `resnet50/stage4b_compile` 428.2 (5 runs, cv 0.9%)
- **step x 1.01** (+1.5%): within run-to-run noise (no measurable change)
- vs baseline: x 5.45

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage4b_compile` (capture `20261117-0546`); this: `stage4c_fused_opt` (capture `20261117-0559`).

| metric | stage4b_compile | stage4c_fused_opt | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.6 | 0.6 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 97.9 | 97.8 | -0.1 pp |
| GPU utilisation (nsys analyze), % | 98.7 | 98.6 | -0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 780.0 | 766.0 | x 0.98 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 359.4 | 349.9 | x 0.97 |
| forward ms | 43.7 | 44.2 | x 1.01 |
| backward ms (step - fwd - opt - h2d) | n/a | n/a | n/a |
| optimizer ms | 6.6 | 2.4 | x 0.37 |
| cuDNN convolutions ms | 57.8 | 58.7 | x 1.02 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 25.6 | 18.7 | x 0.73 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 766 |
| GPU busy (kernel time / profiled time) | 98 % |
| GPU utilisation (nsys analyze) | 98.6 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 1 % (load 1 ms of 143 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 130, ~97 us of CPU each |
| longest kernel queue wait | 235 ms |
| H2D per step | 9.6 MB in 0.8 ms |
| GPU time per step (projected) | 350 ms: fwd 44 ms, bwd ~n/a (step - fwd - opt - h2d), opt 2 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 59 ms (17 %) |
| cuBLAS (GEMMs) | 19 ms (5 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 3.0 | 21 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn` |
| 2.8 | 2 | `triton_red_fused__native_batch_norm_legit_functional_3b2c5815_37` |
| 2.6 | 5 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x128x32_stage5_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 2.6 | 8 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x64x64_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 2.5 | 1 | `triton_poi_fused_add_max_pool2d_with_indices_max_poo_76ff864d_63` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
