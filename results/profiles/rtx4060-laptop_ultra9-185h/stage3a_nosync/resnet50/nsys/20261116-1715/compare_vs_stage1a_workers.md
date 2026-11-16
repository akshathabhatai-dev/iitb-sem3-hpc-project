# stage3a_nosync vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-16 17:23
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool compare -Against stage1a_workers`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- previous:   `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- **step x 1.10** (+10.1%): measurable
- vs baseline: x 2.03

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1a_workers` (capture `20261114-1210`); this: `stage3a_nosync` (capture `20261116-1715`).

| metric | stage1a_workers | stage3a_nosync | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 89.3 | 99.5 | +10.2 pp |
| GPU utilisation (nsys analyze), % | 97.8 | 99.7 | +1.9 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 716.0 | x 1.06 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 599.2 | 1,200.4 | x 2.00 |
| forward ms | 156.0 | 160.8 | x 1.03 |
| backward ms (step - fwd - opt - h2d) | 385.4 | 1,033.2 | x 2.68 |
| optimizer ms | 6.5 | 6.4 | x 0.99 |
| cuDNN convolutions ms | 339.4 | 301.8 | x 0.89 |
| cuDNN BatchNorm ms | 91.2 | 90.8 | x 1.00 |
| cuBLAS GEMMs ms | 20.0 | 23.2 | x 1.16 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool compare`.
