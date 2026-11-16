# stage1b_prefetch vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-16 15:47
- command: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool compare`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1b_prefetch` 117.0 (5 runs, cv 0.7%)
- previous:   `resnet50/stage1a_workers` 99.1 (5 runs, cv 7.2%)
- **step x 1.18** (+18.1%): measurable
- vs baseline: x 1.83

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1a_workers` (capture `20261114-1210`); this: `stage1b_prefetch` (capture `20261114-214046`).

| metric | stage1a_workers | stage1b_prefetch | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 89.3 | 99.3 | +10.0 pp |
| GPU utilisation (nsys analyze), % | 97.8 | 100.0 | +2.2 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 3.0 | 1.0 | x 0.33 |
| kernels per step | 676.0 | 676.0 | x 1.00 |
| H2D MB per step | 38.5 | 38.5 | x 1.00 |
| GPU ms per step (projected) | 599.2 | 560.0 | x 0.93 |
| forward ms | 156.0 | 162.5 | x 1.04 |
| backward ms (step - fwd - opt - h2d) | 385.4 | 390.8 | x 1.01 |
| optimizer ms | 6.5 | 6.6 | x 1.02 |
| cuDNN convolutions ms | 339.4 | 353.8 | x 1.04 |
| cuDNN BatchNorm ms | 91.2 | 93.3 | x 1.02 |
| cuBLAS GEMMs ms | 20.0 | 20.9 | x 1.05 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool compare`.
