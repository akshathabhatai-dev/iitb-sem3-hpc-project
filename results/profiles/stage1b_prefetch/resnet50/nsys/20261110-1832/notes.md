# stage1b_prefetch · resnet50 · nsys · 2026-11-10 18:34

> **Captured with the StreamPrefetcher wait-order bug (fixed 2026-11-14): the before-fix evidence, not stage 1b.**
> The compute stream waited for the *next* batch's copy, so the copy never overlapped compute: a ~6 ms GPU gap at every
> step boundary (GPU utilisation 99.3 % − GPU busy 98.2 % ≈ 6.2 ms/step of copy-only time). The speedup below is from
> the pre-fix suite rows, now in `results/raw/stages_1b_waitstream.csv`. Re-capture after re-timing 1b.
> Details: `docs/plan/2026-11-14-stream-prefetcher-wait-order.md`, `docs/QA_resnet50.md` (stage 1b).

- commit: 158eb5a (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool nsys`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Before -> after

### Speedup (stages suite: repeated, unprofiled runs)

Suite `stages`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1b_prefetch` 116.7 (5 runs, cv 0.7%)
- previous:   `resnet50/stage1a_workers` 113.3 (5 runs, cv 1.0%)
- **step x 1.03** (+3.0%): measurable
- vs baseline: x 1.46

### Profile next to the previous stage (explains the speedup; never quote it as a speed)

Previous: `stage1a_workers` (capture `20261110-1746`); this: `stage1b_prefetch` (capture `20261110-1832`).

| metric | stage1a_workers | stage1b_prefetch | change |
|---|---|---|---|
| load share (CPU: load / step), % | 0.1 | 0.1 | 0.0 pp |
| GPU busy (kernel time / profiled time), % | 95.2 | 98.2 | +3.0 pp |
| GPU utilisation (nsys analyze), % | 97.9 | 99.3 | +1.4 pp |
| GPU idle gaps >= 100 ms | 0.0 | 0.0 | same |
| cudaStreamSynchronize per step | 3.0 | 1.0 | x 0.33 |
| kernels per step | 676.0 | 676.0 | x 1.00 |
| H2D MB per step | 38.5 | 38.5 | x 1.00 |
| GPU ms per step (projected) | 570.0 | 563.9 | x 0.99 |
| forward ms | 166.6 | 169.9 | x 1.02 |
| backward ms (step - fwd - opt - h2d) | 379.7 | n/a | n/a |
| optimizer ms | 8.1 | 8.3 | x 1.03 |
| cuDNN convolutions ms | 295.5 | 299.1 | x 1.01 |
| cuDNN BatchNorm ms | 117.9 | 121.3 | x 1.03 |
| cuBLAS GEMMs ms | 17.1 | 17.3 | x 1.01 |

Re-check later: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool compare`.

## Numbers (profiled run: shares and counts only, never speeds)

| Metric | Value |
|---|---|
| steps profiled | 20 |
| kernels per step | 676 |
| GPU busy (kernel time / profiled time) | 98 % |
| GPU utilisation (nsys analyze) | 99.3 % |
| GPU idle gaps >= 100 ms | none |
| load share (CPU: load / step) | 0 % (load 1 ms of 565 ms per step) |
| cudaStreamSynchronize per step | 1.0 |
| kernel launches per step | 676, ~14 us of CPU each |
| longest kernel queue wait | 573 ms |
| H2D per step | 38.5 MB in 6.0 ms |
| GPU time per step (projected) | 564 ms: fwd 170 ms, bwd ~n/a (step - fwd - opt - h2d), opt 8 ms, h2d n/a |
| cuDNN, not BatchNorm (convolutions) | 299 ms (53 %) |
| cuDNN BatchNorm | 121 ms (22 %) |
| cuBLAS (GEMMs) | 17 ms (3 %) |

## Top kernels (pick the Nsight Compute stems from these; guide section 5)

| Time % | per step | Kernel |
|---|---|---|
| 9.0 | 33 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 8.1 | 15 | `void wgrad_alg0_engine<float, (int)128, (int)5, (int)5, (int)3, (int)3, (int)3, (bool)0, (int)512>(int, int, int, const T1 *, int, T1 *, const T1 *, kernel_grad_params, unsigned long long, int, float, int, int, int, int)` |
| 7.8 | 49 | `void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, void at::native::<unnamed>::threshold_kernel_impl<float>(at::TensorIteratorBase &, T1, T1)::[lambda(float, float) (instance 1)]>, std::array<char *, (unsigned long long)3>, (bool)0>(int, T2, T3)` |
| 7.0 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` |
| 6.9 | 20 | `void cudnn::detail::dgrad_engine<float, (int)512, (int)6, (int)5, (int)3, (int)3, (int)3, (bool)0>(int, int, int, const T1 *, int, const T1 *, int, T1 *, kernel_grad_params, unsigned long long, int, unsigned long long, int, float, int, int, int)` |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] the stage view from guide section 6 (baseline: `load_gap.png`)
- [ ] `kernels_top10.png`
