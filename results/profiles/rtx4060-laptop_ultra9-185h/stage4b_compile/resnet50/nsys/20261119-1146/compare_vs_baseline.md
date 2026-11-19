# stage4b_compile vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-19 11:47
- command: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare -Against baseline`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- previous:   `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- **step x 1.07** (+7.3%): measurable
- vs baseline: x 5.52

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `baseline` (capture `20261027-2228`); this: `stage4b_compile` (capture `20261119-1146`).

| metric | baseline | stage4b_compile | change |
|---|---|---|---|
| load share (CPU: load / step), % | 33.2 | 0.3 | -32.9 pp |
| GPU busy (kernel time / profiled time), % | 65.8 | 98.6 | +32.8 pp |
| GPU utilisation (nsys analyze), % | 67.4 | 99.3 | +31.9 pp |
| GPU idle gaps >= 100 ms | 19.0 | 0.0 | x 0.00 |
| cudaStreamSynchronize per step | 3.0 | 0.0 | x 0.00 |
| kernels per step | 676.0 | 742.0 | x 1.10 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 547.2 | 431.5 | x 0.79 |
| forward ms | 157.0 | 56.4 | x 0.36 |
| backward ms (step - fwd - opt - h2d) | 379.4 | 369.1 | x 0.97 |
| optimizer ms | 6.5 | 6.1 | x 0.94 |
| cuDNN convolutions ms | 341.1 | 94.8 | x 0.28 |
| cuDNN BatchNorm ms | 91.2 | 0.0 | x 0.00 |
| cuBLAS GEMMs ms | 20.1 | 33.3 | x 1.66 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage4b_compile -Tool compare`.
