# stage1a_workers vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-14 21:27
- command: `tools\capture.bat -Model resnet50 -Stage stage1a_workers -Tool compare`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1a_workers` 99.1 (5 runs, cv 7.2%)
- previous:   `resnet50/baseline` 63.8 (5 runs, cv 3.3%)
- **step x 1.55** (+55.3%): measurable
- vs baseline: x 1.55

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage1a_workers` (capture `20261114-1210`).

| metric | baseline | stage1a_workers | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.1 | -33.1 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 89.3 | +23.5 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 97.8 | +30.4 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 3.0 | x 1.00 |
| kernels per step | 676.0 | 676.0 | x 1.00 |
| H2D MB per step | 38.5 | 38.5 | x 1.00 |
| GPU ms per step (projected) | 547.2 | 599.2 | x 1.10 |
| forward ms | 157.0 | 156.0 | x 0.99 |
| backward ms (step - fwd - opt - h2d) | 379.4 | 385.4 | x 1.02 |
| optimizer ms | 6.5 | 6.5 | x 1.00 |
| cuDNN convolutions ms | 341.1 | 339.4 | x 1.00 |
| cuDNN BatchNorm ms | 91.2 | 91.2 | x 1.00 |
| cuBLAS GEMMs ms | 20.1 | 20.0 | x 0.99 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage1a_workers -Tool compare`.
