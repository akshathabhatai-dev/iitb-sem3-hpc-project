# stage4b_compile · resnet50 · nsys · 2026-11-17 05:47

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4b_compile` 428.2 (5 runs, cv 0.9%)
- previous:   `resnet50/stage4a_channels_last` 413.4 (5 runs, cv 0.3%)
- **step x 1.04** (+3.6%): measurable
- vs baseline: x 5.37

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage4a_channels_last` (capture `20261115-1858`); this: `stage4b_compile` (capture `20261117-0546`).

| metric | stage4a_channels_last | stage4b_compile | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.5 | 0.6 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 98.1 | 97.9 | -0.2 pp |
| GPU utilisation (nsys analyze), % | 98.8 | 98.7 | -0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 900.0 | 780.0 | x 0.87 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 348.6 | 359.4 | x 1.03 |
| forward ms | 60.7 | 43.7 | x 0.72 |
| backward ms (step - fwd - opt - h2d) | n/a | n/a | n/a |
| optimizer ms | 6.5 | 6.6 | x 1.02 |
| cuDNN convolutions ms | 55.8 | 57.8 | x 1.04 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 20.7 | 25.6 | x 1.24 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 780 |
| GPU busy (kernel time / profiled time) | 98 % |
| GPU utilisation (nsys analyze) | 98.7 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 1 % (load 1 ms of 146 ms per step) |
| cudaStreamSynchronize per step | 0.0 |
| kernel launches per step | 146, ~103 us of CPU each |
| longest kernel queue wait | 240 ms |
| H2D per step | 9.6 MB in 0.8 ms |
| GPU time per step (projected) | 359 ms: fwd 44 ms, bwd ~n/a (step - fwd - opt - h2d), opt 7 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 58 ms (16 %) |
| cuBLAS (GEMMs) | 26 ms (7 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 3.1 | 22 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn` |
| 2.7 | 2 | `triton_red_fused__native_batch_norm_legit_functional_3b2c5815_37` |
| 2.7 | 3 | `void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMetadata<(int)2>, at::native::<unnamed>::BinaryOpListAlphaFunctor<float, (int)2, (int)2, (int)0>, std::plus<float>, float>(T1, T2, T3...)` |
| 2.5 | 19 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nt` |
| 2.5 | 1 | `triton_poi_fused_add_max_pool2d_with_indices_max_poo_76ff864d_63` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
