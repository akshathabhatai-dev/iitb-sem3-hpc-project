# stage4b_compile vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-19 15:36
- command: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- previous:   `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- **step x 1.07** (+7.3%): measurable
- vs baseline: x 5.52

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage4a_channels_last` (capture `20261119-0005`); this: `stage4b_compile` (capture `20261119-1534`).

| metric | stage4a_channels_last | stage4b_compile | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.3 | 0.4 | +0.1 pp |
| GPU busy (kernel time / profiled time), % | 98.8 | 98.6 | -0.2 pp |
| GPU utilisation (nsys analyze), % | 99.4 | 99.3 | -0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 0.0 | 0.0 | same |
| kernels per step | 894.0 | 753.0 | x 0.84 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 424.5 | 427.0 | x 1.01 |
| forward ms | 74.2 | 55.8 | x 0.75 |
| backward ms (step - fwd - opt - h2d) | 344.0 | 365.1 | x 1.06 |
| optimizer ms | 6.3 | 6.1 | x 0.97 |
| cuDNN convolutions ms | 89.9 | 94.1 | x 1.05 |
| cuDNN BatchNorm ms | 0.0 | 0.0 | same |
| cuBLAS GEMMs ms | 34.4 | 37.2 | x 1.08 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare`.
