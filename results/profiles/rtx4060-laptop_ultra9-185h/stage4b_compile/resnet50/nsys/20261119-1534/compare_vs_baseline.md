# stage4b_compile vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-19 15:36
- command: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare -Against baseline`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- previous:   `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- **step x 1.07** (+7.3%): measurable
- vs baseline: x 5.52

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage4b_compile` (capture `20261119-1534`).

| metric | baseline | stage4b_compile | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.4 | -32.8 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 98.6 | +32.8 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 99.3 | +31.9 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 753.0 | x 1.11 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 547.2 | 427.0 | x 0.78 |
| forward ms | 157.0 | 55.8 | x 0.36 |
| backward ms (step - fwd - opt - h2d) | 379.4 | 365.1 | x 0.96 |
| optimizer ms | 6.5 | 6.1 | x 0.94 |
| cuDNN convolutions ms | 341.1 | 94.1 | x 0.28 |
| cuDNN BatchNorm ms | 91.2 | 0.0 | x 0.00 |
| cuBLAS GEMMs ms | 20.1 | 37.2 | x 1.85 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare`.
