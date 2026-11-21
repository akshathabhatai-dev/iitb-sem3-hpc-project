# stage4c_fused_opt vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-19 12:28
- command: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool compare`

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
