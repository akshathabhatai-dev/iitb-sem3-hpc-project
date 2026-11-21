# stage3b_tf32 vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-17 22:22
- command: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare -Against stage2a_uint8_gpu`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- previous:   `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- **step x 1.21** (+21.0%): measurable
- vs baseline: x 2.46

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage2a_uint8_gpu` (capture `20261115-1506`); this: `stage3b_tf32` (capture `20261117-2159`).

| metric | stage2a_uint8_gpu | stage3b_tf32 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.4 | 99.4 | 0.0 pp |
| GPU utilisation (nsys analyze), % | 99.6 | 99.7 | +0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 0.0 | x 0.00 |
| kernels per step | 679.0 | 711.0 | x 1.05 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 560.3 | 1,009.2 | x 1.80 |
| forward ms | 163.9 | 145.1 | x 0.89 |
| backward ms (step - fwd - opt - h2d) | 389.9 | 858.0 | x 2.20 |
| optimizer ms | 6.5 | 6.1 | x 0.94 |
| cuDNN convolutions ms | 356.6 | 227.8 | x 0.64 |
| cuDNN BatchNorm ms | 91.8 | 85.5 | x 0.93 |
| cuBLAS GEMMs ms | 21.2 | 91.7 | x 4.33 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3b_tf32 -Tool compare`.
