# stage4c_fused_opt vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-19 15:39
- command: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool compare`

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
