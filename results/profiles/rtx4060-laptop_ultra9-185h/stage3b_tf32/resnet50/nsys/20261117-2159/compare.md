# stage3b_tf32 vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-17 22:16
- command: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- previous:   `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- **step x 1.21** (+21.0%): measurable
- vs baseline: x 2.46

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage3a_nosync` (capture `20261116-1715`); this: `stage3b_tf32` (capture `20261117-2159`).

| metric | stage3a_nosync | stage3b_tf32 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.5 | 99.4 | -0.1 pp |
| GPU utilisation (nsys analyze), % | 99.7 | 99.7 | 0.0 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 716.0 | 711.0 | x 0.99 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 1,200.4 | 1,009.2 | x 0.84 |
| forward ms | 160.8 | 145.1 | x 0.90 |
| backward ms (step - fwd - opt - h2d) | 1,033.2 | 858.0 | x 0.83 |
| optimizer ms | 6.4 | 6.1 | x 0.95 |
| cuDNN convolutions ms | 301.8 | 227.8 | x 0.75 |
| cuDNN BatchNorm ms | 90.8 | 85.5 | x 0.94 |
| cuBLAS GEMMs ms | 23.2 | 91.7 | x 3.96 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare`.
