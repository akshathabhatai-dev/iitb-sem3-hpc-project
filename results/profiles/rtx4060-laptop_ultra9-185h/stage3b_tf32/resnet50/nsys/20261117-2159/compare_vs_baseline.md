# stage3b_tf32 vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-17 22:22
- command: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare -Against baseline`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- previous:   `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- **step x 1.21** (+21.0%): measurable
- vs baseline: x 2.46

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage3b_tf32` (capture `20261117-2159`).

| metric | baseline | stage3b_tf32 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.1 | -33.1 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 99.4 | +33.6 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 99.7 | +32.3 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 711.0 | x 1.05 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 547.2 | 1,009.2 | x 1.84 |
| forward ms | 157.0 | 145.1 | x 0.92 |
| backward ms (step - fwd - opt - h2d) | 379.4 | 858.0 | x 2.26 |
| optimizer ms | 6.5 | 6.1 | x 0.94 |
| cuDNN convolutions ms | 341.1 | 227.8 | x 0.67 |
| cuDNN BatchNorm ms | 91.2 | 85.5 | x 0.94 |
| cuBLAS GEMMs ms | 20.1 | 91.7 | x 4.56 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare`.
