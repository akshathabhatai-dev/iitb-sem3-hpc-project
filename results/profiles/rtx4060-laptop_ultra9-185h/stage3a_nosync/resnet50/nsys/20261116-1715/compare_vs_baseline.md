# stage3a_nosync vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-16 17:23
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool compare -Against baseline`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- previous:   `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- **step x 1.10** (+10.1%): measurable
- vs baseline: x 2.03

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage3a_nosync` (capture `20261116-1715`).

| metric | baseline | stage3a_nosync | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.1 | -33.1 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 99.5 | +33.7 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 99.7 | +32.3 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 716.0 | x 1.06 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 547.2 | 1,200.4 | x 2.19 |
| forward ms | 157.0 | 160.8 | x 1.02 |
| backward ms (step - fwd - opt - h2d) | 379.4 | 1,033.2 | x 2.72 |
| optimizer ms | 6.5 | 6.4 | x 0.99 |
| cuDNN convolutions ms | 341.1 | 301.8 | x 0.88 |
| cuDNN BatchNorm ms | 91.2 | 90.8 | x 1.00 |
| cuBLAS GEMMs ms | 20.1 | 23.2 | x 1.15 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool compare`.
