# stage3a_nosync vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-16 17:23
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool compare -Against stage2a_uint8_gpu`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- previous:   `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- **step x 1.10** (+10.1%): measurable
- vs baseline: x 2.03

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage2a_uint8_gpu` (capture `20261115-1506`); this: `stage3a_nosync` (capture `20261116-1715`).

| metric | stage2a_uint8_gpu | stage3a_nosync | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.4 | 99.5 | +0.1 pp |
| GPU utilisation (nsys analyze), % | 99.6 | 99.7 | +0.1 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 0.0 | x 0.00 |
| kernels per step | 679.0 | 716.0 | x 1.05 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 560.3 | 1,200.4 | x 2.14 |
| forward ms | 163.9 | 160.8 | x 0.98 |
| backward ms (step - fwd - opt - h2d) | 389.9 | 1,033.2 | x 2.65 |
| optimizer ms | 6.5 | 6.4 | x 0.99 |
| cuDNN convolutions ms | 356.6 | 301.8 | x 0.85 |
| cuDNN BatchNorm ms | 91.8 | 90.8 | x 0.99 |
| cuBLAS GEMMs ms | 21.2 | 23.2 | x 1.09 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool compare`.
