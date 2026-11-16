# stage2a_uint8_gpu vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-16 15:47
- command: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool compare`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2a_uint8_gpu` 117.8 (5 runs, cv 0.2%)
- previous:   `resnet50/stage1b_prefetch` 117.0 (5 runs, cv 0.7%)
- **step x 1.01** (+0.7%): within run-to-run noise (no measurable change)
- vs baseline: x 1.85

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1b_prefetch` (capture `20261114-214046`); this: `stage2a_uint8_gpu` (capture `20261115-1506`).

| metric | stage1b_prefetch | stage2a_uint8_gpu | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.3 | 99.4 | +0.1 pp |
| GPU utilisation (nsys analyze), % | 100.0 | 99.6 | -0.4 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 1.0 | x 1.00 |
| kernels per step | 676.0 | 679.0 | x 1.00 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 560.0 | 560.3 | x 1.00 |
| forward ms | 162.5 | 163.9 | x 1.01 |
| backward ms (step - fwd - opt - h2d) | 390.8 | 389.9 | x 1.00 |
| optimizer ms | 6.6 | 6.5 | x 0.98 |
| cuDNN convolutions ms | 353.8 | 356.6 | x 1.01 |
| cuDNN BatchNorm ms | 93.3 | 91.8 | x 0.98 |
| cuBLAS GEMMs ms | 20.9 | 21.2 | x 1.01 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool compare`.
