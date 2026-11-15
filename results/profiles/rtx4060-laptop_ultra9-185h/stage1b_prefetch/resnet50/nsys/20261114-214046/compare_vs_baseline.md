# stage1b_prefetch vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-15 11:44
- command: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool compare -Against baseline`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1b_prefetch` 117.0 (5 runs, cv 0.7%)
- previous:   `resnet50/stage1a_workers` 99.1 (5 runs, cv 7.2%)
- **step x 1.18** (+18.1%): measurable
- vs baseline: x 1.83

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage1b_prefetch` (capture `20261114-214046`).

| metric | baseline | stage1b_prefetch | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.1 | -33.1 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 99.3 | +33.5 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 100.0 | +32.6 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 1.0 | x 0.33 |
| kernels per step | 676.0 | 676.0 | x 1.00 |
| H2D MB per step | 38.5 | 38.5 | x 1.00 |
| GPU ms per step (projected) | 547.2 | 560.0 | x 1.02 |
| forward ms | 157.0 | 162.5 | x 1.03 |
| backward ms (step - fwd - opt - h2d) | 379.4 | n/a | n/a |
| optimizer ms | 6.5 | 6.6 | x 1.02 |
| cuDNN convolutions ms | 341.1 | 353.8 | x 1.04 |
| cuDNN BatchNorm ms | 91.2 | 93.3 | x 1.02 |
| cuBLAS GEMMs ms | 20.1 | 20.9 | x 1.04 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool compare`.
