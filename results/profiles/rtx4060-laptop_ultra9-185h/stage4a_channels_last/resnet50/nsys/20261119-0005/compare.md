# stage4a_channels_last vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-19 00:06
- command: `tools\capture.bat -Model resnet50 -Stage stage4a_channels_last -Tool compare`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- previous:   `resnet50/stage3c_bf16` 274.9 (5 runs, cv 0.2%)
- **step x 1.19** (+19.5%): measurable
- vs baseline: x 5.15

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage3c_bf16` (capture `20261118-1446`); this: `stage4a_channels_last` (capture `20261119-0005`).

| metric | stage3c_bf16 | stage4a_channels_last | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.2 | 0.3 | +0.1 pp |
| GPU busy (kernel time / profiled time), % | 98.7 | 98.8 | 0.0 pp |
| GPU utilisation (nsys analyze), % | 98.8 | 99.4 | +0.6 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 955.0 | 894.0 | x 0.94 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 488.4 | 424.5 | x 0.87 |
| forward ms | 88.6 | 74.2 | x 0.84 |
| backward ms (step - fwd - opt - h2d) | 393.7 | 344.0 | x 0.87 |
| optimizer ms | 6.2 | 6.3 | x 1.01 |
| cuDNN convolutions ms | 126.8 | 89.9 | x 0.71 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 40.0 | 34.4 | x 0.86 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4a_channels_last -Tool compare`.
