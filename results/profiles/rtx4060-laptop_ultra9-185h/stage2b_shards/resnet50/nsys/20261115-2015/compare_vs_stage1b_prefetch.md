# stage2b_shards vs previous stage, resnet50 (compare)

- machine: rtx4060-laptop_ultra9-185h
- written: 2026-11-15 20:31
- command: `tools\capture.bat -Model resnet50 -Stage stage2b_shards -Tool compare -Against stage1b_prefetch`

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- previous:   `resnet50/stage2a_uint8_gpu` 117.8 (5 runs, cv 0.2%)
- **step x 1.00** (+0.1%): within run-to-run noise (no measurable change)
- vs baseline: x 1.85

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1b_prefetch` (capture `20261114-214046`); this: `stage2b_shards` (capture `20261115-2015`).

| metric | stage1b_prefetch | stage2b_shards | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 99.3 | 99.4 | +0.1 pp |
| GPU utilisation (nsys analyze), % | 100.0 | 99.6 | -0.4 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 1.0 | 1.0 | x 1.00 |
| kernels per step | 676.0 | 679.0 | x 1.00 |
| H2D MB per step | 38.5 | 9.6 | x 0.25 |
| GPU ms per step (projected) | 560.0 | 558.1 | x 1.00 |
| forward ms | 162.5 | 162.6 | x 1.00 |
| backward ms (step - fwd - opt - h2d) | n/a | n/a | n/a |
| optimizer ms | 6.6 | 6.6 | x 1.00 |
| cuDNN convolutions ms | 353.8 | 352.2 | x 1.00 |
| cuDNN BatchNorm ms | 93.3 | 92.8 | x 0.99 |
| cuBLAS GEMMs ms | 20.9 | 20.8 | x 0.99 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage2b_shards -Tool compare`.
