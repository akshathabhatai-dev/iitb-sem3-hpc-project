# stage4c_fused_opt vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-19 15:39
- command: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool compare -Against baseline`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4c_fused_opt` 358.0 (5 runs, cv 0.2%)
- previous:   `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- **step x 1.02** (+1.6%): within run-to-run noise (no measurable change)
- vs baseline: x 5.61

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage4c_fused_opt` (capture `20261119-1537`).

| metric | baseline | stage4c_fused_opt | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.4 | -32.8 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 98.4 | +32.6 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 99.1 | +31.7 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 753.0 | x 1.11 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 547.2 | 436.6 | x 0.80 |
| forward ms | 157.0 | 61.2 | x 0.39 |
| backward ms (step - fwd - opt - h2d) | 379.4 | 373.1 | x 0.98 |
| optimizer ms | 6.5 | 2.3 | x 0.35 |
| cuDNN convolutions ms | 341.1 | 100.0 | x 0.29 |
| cuDNN BatchNorm ms | 91.2 | 0.0 | x 0.00 |
| cuBLAS GEMMs ms | 20.1 | 36.8 | x 1.83 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4c_fused_opt -Tool compare`.
