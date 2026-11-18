# stage3b_tf32 vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-17 22:21
- command: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare -Against stage1a_workers`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- previous:   `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- **step x 1.21** (+21.0%): measurable
- vs baseline: x 2.46

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1a_workers` (capture `20261114-1210`); this: `stage3b_tf32` (capture `20261117-2159`).

| metric | stage1a_workers | stage3b_tf32 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 89.3 | 99.4 | +10.1 pp |
| GPU utilisation (nsys analyze), % | 97.8 | 99.7 | +1.9 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 711.0 | x 1.05 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 599.2 | 1,009.2 | x 1.68 |
| forward ms | 156.0 | 145.1 | x 0.93 |
| backward ms (step - fwd - opt - h2d) | 385.4 | 858.0 | x 2.23 |
| optimizer ms | 6.5 | 6.1 | x 0.94 |
| cuDNN convolutions ms | 339.4 | 227.8 | x 0.67 |
| cuDNN BatchNorm ms | 91.2 | 85.5 | x 0.94 |
| cuBLAS GEMMs ms | 20.0 | 91.7 | x 4.59 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare`.
