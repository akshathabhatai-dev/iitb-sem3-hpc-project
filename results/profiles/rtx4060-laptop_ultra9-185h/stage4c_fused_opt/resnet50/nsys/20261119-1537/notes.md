# stage4c_fused_opt · resnet50 · nsys · 2026-11-19 15:39

- machine: rtx4060-laptop_ultra9-185h
- commit: e72cd72 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool nsys -WarmupS 120`
- saw: The optimizer's `multi_tensor_apply` block (3.3 %, once per step in 4b's `kernels.png`) is no longer among the top kernel groups, and the GPU-projected `opt` time drops from 6.1 to 2.3 ms per step. Everything else matches 4b: the same `triton_` and tensor-core kernels, 753 kernels/step. That fits step x 1.02 (within noise): the optimizer was under 2 % of the step

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4c_fused_opt` 358.0 (5 runs, cv 0.2%)
- previous:   `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- **step x 1.02** (+1.6%): within run-to-run noise (no measurable change)
- vs baseline: x 5.61

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage4b_compile` (capture `20261119-1534`); this: `stage4c_fused_opt` (capture `20261119-1537`).

| metric | stage4b_compile | stage4c_fused_opt | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.4 | 0.4 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 98.6 | 98.4 | -0.1 pp |
| GPU utilisation (nsys analyze), % | 99.3 | 99.1 | -0.2 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 753.0 | 753.0 | x 1.00 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 427.0 | 436.6 | x 1.02 |
| forward ms | 55.8 | 61.2 | x 1.10 |
| backward ms (step - fwd - opt - h2d) | 365.1 | 373.1 | x 1.02 |
| optimizer ms | 6.1 | 2.3 | x 0.38 |
| cuDNN convolutions ms | 94.1 | 100.0 | x 1.06 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 37.2 | 36.8 | x 0.99 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 753 |
| GPU busy (kernel time / profiled time) | 98 % |
| GPU utilisation (nsys analyze) | 99.1 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 179 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 157, ~131 us of CPU each |
| longest kernel queue wait | 362 ms |
| H2D per step | 9.6 MB in 0.9 ms |
| GPU time per step (projected) | 437 ms: fwd 61 ms, bwd ~373 ms (step - fwd - opt - h2d), opt 2 ms, h2d 0 ms, load (side-stream prefetch, overlapped) 3 ms |
| cuDNN, not BatchNorm (convolutions) | 100 ms (23 %) |
| cuBLAS (GEMMs) | 37 ms (8 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 4.6 | 11 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize128x64x32_stage5_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 4.4 | 21 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn` |
| 3.6 | 18 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nt` |
| 3.3 | 7 | `sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize128x128x32_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn` |
| 2.5 | 10 | `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_tn` |

## Screenshots

- [ ] `timeline_2steps.png`: not taken
- [ ] the stage view (GPU-projected `opt` range): not taken
- [x] [`top_kernel.png`](top_kernel.png) (kernel summary): Kernels row per group over ~1.5 steps (no `multi_tensor_apply` group) and the summary: xmma wgrad 4.6 %, `ampere_bf16_s1688gemm` nn 4.4 % / nt 3.6 %, xmma fprop 3.3 %
