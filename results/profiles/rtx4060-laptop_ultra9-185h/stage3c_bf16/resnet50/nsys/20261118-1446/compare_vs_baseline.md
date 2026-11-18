# stage3c_bf16 vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-18 14:48
- command: `tools\capture.bat -Model resnet50 -Stage stage3c_bf16 -Tool compare -Against baseline`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3c_bf16` 274.9 (5 runs, cv 0.2%)
- previous:   `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- **step x 1.75** (+75.1%): measurable
- vs baseline: x 4.31

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage3c_bf16` (capture `20261118-1446`).

| metric | baseline | stage3c_bf16 | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.2 | -33.0 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 98.7 | +32.9 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 98.8 | +31.4 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 955.0 | x 1.41 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 547.2 | 488.4 | x 0.89 |
| forward ms | 157.0 | 88.6 | x 0.56 |
| backward ms (step - fwd - opt - h2d) | 379.4 | 393.7 | x 1.04 |
| optimizer ms | 6.5 | 6.2 | x 0.96 |
| cuDNN convolutions ms | 341.1 | 126.8 | x 0.37 |
| cuDNN BatchNorm ms | 91.2 | 0.0 | x 0.00 |
| cuBLAS GEMMs ms | 20.1 | 40.0 | x 1.99 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3c_bf16 -Tool compare`.
