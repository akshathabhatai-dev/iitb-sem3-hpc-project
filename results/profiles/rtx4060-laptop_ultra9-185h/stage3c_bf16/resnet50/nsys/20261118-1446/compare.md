# stage3c_bf16 vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-18 14:48
- command: `tools\capture.bat -Model resnet50 -Stage stage3c_bf16 -Tool compare`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3c_bf16` 274.9 (5 runs, cv 0.2%)
- previous:   `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- **step x 1.75** (+75.1%): measurable
- vs baseline: x 4.31

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage3b_tf32` (capture `20261117-2159`); this: `stage3c_bf16` (capture `20261118-1446`).

| metric | stage3b_tf32 | stage3c_bf16 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.2 | +0.1 pp |
| GPU busy (kernel time / profiled time), % | 99.4 | 98.7 | -0.6 pp |
| GPU utilisation (nsys analyze), % | 99.7 | 98.8 | -0.9 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 711.0 | 955.0 | x 1.34 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 1,009.2 | 488.4 | x 0.48 |
| forward ms | 145.1 | 88.6 | x 0.61 |
| backward ms (step - fwd - opt - h2d) | 858.0 | 393.7 | x 0.46 |
| optimizer ms | 6.1 | 6.2 | x 1.02 |
| cuDNN convolutions ms | 227.8 | 126.8 | x 0.56 |
| cuDNN BatchNorm ms | 85.5 | 0.0 | x 0.00 |
| cuBLAS GEMMs ms | 91.7 | 40.0 | x 0.44 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3c_bf16 -Tool compare`.
