# stage2a_uint8_gpu vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-15 16:50
- command: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool compare -Against stage1a_workers`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2a_uint8_gpu` 117.8 (5 runs, cv 0.2%)
- previous:   `resnet50/stage1b_prefetch` 117.0 (5 runs, cv 0.7%)
- **step x 1.01** (+0.7%): within run-to-run noise (no measurable change)
- vs baseline: x 1.85

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1a_workers` (capture `20261114-1210`); this: `stage2a_uint8_gpu` (capture `20261115-1506`).

| metric | stage1a_workers | stage2a_uint8_gpu | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 89.3 | 99.4 | +10.1 pp |
| GPU utilisation (nsys analyze), % | 97.8 | 99.6 | +1.8 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 3.0 | 1.0 | x 0.33 |
| kernels per step | 676.0 | 679.0 | x 1.00 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 599.2 | 560.3 | x 0.94 |
| forward ms | 156.0 | 163.9 | x 1.05 |
| backward ms (step - fwd - opt - h2d) | 385.4 | n/a | n/a |
| optimizer ms | 6.5 | 6.5 | x 1.00 |
| cuDNN convolutions ms | 339.4 | 356.6 | x 1.05 |
| cuDNN BatchNorm ms | 91.2 | 91.8 | x 1.01 |
| cuBLAS GEMMs ms | 20.0 | 21.2 | x 1.06 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool compare`.
