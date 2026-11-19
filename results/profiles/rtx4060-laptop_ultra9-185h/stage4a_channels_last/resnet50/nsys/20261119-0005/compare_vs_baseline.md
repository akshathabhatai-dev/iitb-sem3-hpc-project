# stage4a_channels_last vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-19 00:06
- command: `tools\capture.bat -Model resnet50 -Stage stage4a_channels_last -Tool compare -Against baseline`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- previous:   `resnet50/stage3c_bf16` 274.9 (5 runs, cv 0.2%)
- **step x 1.19** (+19.5%): measurable
- vs baseline: x 5.15

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage4a_channels_last` (capture `20261119-0005`).

| metric | baseline | stage4a_channels_last | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.3 | -32.9 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 98.8 | +33.0 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 99.4 | +32.0 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 894.0 | x 1.32 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 547.2 | 424.5 | x 0.78 |
| forward ms | 157.0 | 74.2 | x 0.47 |
| backward ms (step - fwd - opt - h2d) | 379.4 | 344.0 | x 0.91 |
| optimizer ms | 6.5 | 6.3 | x 0.97 |
| cuDNN convolutions ms | 341.1 | 89.9 | x 0.26 |
| cuDNN BatchNorm ms | 91.2 | 0.0 | x 0.00 |
| cuBLAS GEMMs ms | 20.1 | 34.4 | x 1.71 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4a_channels_last -Tool compare`.
