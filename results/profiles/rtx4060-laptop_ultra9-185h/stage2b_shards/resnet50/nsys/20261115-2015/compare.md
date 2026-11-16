# stage2b_shards vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-16 15:47
- command: `tools\capture.bat -Model resnet50 -Stage stage2b_shards -Tool compare`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- previous:   `resnet50/stage2a_uint8_gpu` 117.8 (5 runs, cv 0.2%)
- **step x 1.00** (+0.1%): within run-to-run noise (no measurable change)
- vs baseline: x 1.85

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage2a_uint8_gpu` (capture `20261115-1506`); this: `stage2b_shards` (capture `20261115-2015`).

| metric | stage2a_uint8_gpu | stage2b_shards | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.4 | 99.4 | 0.0 pp |
| GPU utilisation (nsys analyze), % | 99.6 | 99.6 | 0.0 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 1.0 | x 1.00 |
| kernels per step | 679.0 | 679.0 | x 1.00 |
| H2D MB per step | 9.6 | 9.6 | x 1.00 |
| GPU ms per step (projected) | 560.3 | 558.1 | x 1.00 |
| forward ms | 163.9 | 162.6 | x 0.99 |
| backward ms (step - fwd - opt - h2d) | 389.9 | 388.9 | x 1.00 |
| optimizer ms | 6.5 | 6.6 | x 1.02 |
| cuDNN convolutions ms | 356.6 | 352.2 | x 0.99 |
| cuDNN BatchNorm ms | 91.8 | 92.8 | x 1.01 |
| cuBLAS GEMMs ms | 21.2 | 20.8 | x 0.98 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage2b_shards -Tool compare`.
