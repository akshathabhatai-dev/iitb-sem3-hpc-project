# baseline · resnet50 · nsys · 2026-10-25 09:38

- commit: 304a3bd (working tree also had `tools/warm_cache.py` + doc edits; neither is in the profiled code path)
- pre-flight: passed (AC, best_performance, power limit 35 W at idle)
- cache: warm (`uv run python -m tools.warm_cache` right before: 101,102 files, 7.16 GiB in 18.8 s)
- command:
  ```powershell
  & $NSYS profile -t cuda,nvtx,cuDNN,cublas --capture-range=cudaProfilerApi --capture-range-end=stop `
      --cuda-memory-usage=true --gpu-metrics-devices=all --force-overwrite=true -o "$OUT\raw\nsys" `
      $PY tools/venv_exec.py -m tools.profile_run --config configs/resnet50/baseline.toml --steps 20 --warmup-s 45
  ```
  (the report was written to nsys's temp folder because `$OUT` was stale, then moved here; same capture)
- saw: <fill in from the GUI: GPU idle while `load` runs on the main thread; the per-step sync>

## Numbers (20 steps; profiled, so shares and counts only, no speeds)

| Metric | Value | Suite reference (Step 1, `r0_naive`) |
|---|---|---|
| load share (`:load` ÷ `:step`, CPU side) | 30 % (264 of 887 ms) | data-wait 27 % |
| GPU busy (kernel time ÷ `:profiled`) | 69 % | GPU span 72 % |
| kernels per step | 676 | |
| `cudaStreamSynchronize` per step | 3 (`loss.item()` + pageable H2D copies) | |
| H2D per step | 38.5 MB in 2 copies (images 64×3×224×224 float32 + labels), 6.1 ms | H2D 0.9 % of the step |
| D2H per step | 1 copy (the loss) | |
| time share, convolution kernels (wgrad / dgrad / scudnn …) | ~56 % | |
| time share, element-wise + BatchNorm + reductions | ~40 % | |

The two shares come from classifying kernel names, so they're approximate. They're the FP32 starting point for
the "why ~1.8× and not 2×" analysis at stage 3c: the element-wise 40 % gains nothing from tensor cores.

## Findings (baseline bottlenecks)

Sources: the GUI rows named below, plus `nsys stats` reports (`nsys_nvtx_gpu_proj_sum.csv`, `nsys_nvtx_kern_sum.csv`,
`nsys_cuda_kern_exec_sum.csv`) and `nsys analyze` expert rules (`analyze_*.csv`), all from this capture.

1. **Loading and compute run one after the other; the GPU idles ~30 % of every step.** The `gpu_gaps` rule finds 19 GPU
   gaps of 219–318 ms (mean 266 ms), one between every two steps. Each lines up with the main thread's `load` range, i.e.
   PIL decoding JPEGs in the training process. GPU utilisation over the 20 steps: 70.7 % (`gpu_time_util`).
   GUI: gaps in *CUDA HW* under each `load`; *SMs Active* ≈ 0 there. → Fixed by stages 1a (worker processes) and 1b (prefetch).
2. **The CPU waits for the GPU at the end of every step.** `cuda_api_sync`: one `cudaStreamSynchronize` of ~580 ms per
   step, from `loss.item()`. The CPU can't start the next batch until the GPU has finished this one.
   GUI: the long green blocks in the main thread's *CUDA API* row. → Removed in stage 3a.
3. **Host-to-device copies use pageable memory, but they are cheap.** `cuda_memcpy_async` flags 40 copies (2 per step)
   from pageable memory, the image batch being 38.5 MB in ~6.3 ms. That's 0.7 % of a step, so PCIe is not a bottleneck.
   Everything runs on one stream (*Default stream 7*: 99.2 %), so a copy can never overlap compute. → Pinned memory and a
   side stream in stage 1b; 4× fewer bytes in stage 2a.
4. **Where the GPU's 622 ms per step goes (FP32).** GPU-projected NVTX (`nsys_nvtx_gpu_proj_sum.csv`):

   | Part | ms / step | share |
   |---|---|---|
   | cuDNN convolutions (`cudnnBackendExecute`, fwd + bwd) | 355 | 57 % |
   | cuDNN BatchNorm (fwd 45 + bwd 78) | 123 | 20 % |
   | cuBLAS fully-connected layer | 21 | 3 % |
   | optimizer (`opt`) + H2D (`h2d`) | 8 + 6 | 2 % |
   | the rest: ReLU backward (44), residual/gradient adds (25), max-pool backward, loss, gaps | ~109 | 18 % |

   By phase: forward 180 ms, backward ≈ 430 ms (step GPU span − fwd − opt − h2d), optimizer 8 ms. Backward ≈ 2.4×
   forward.
   **Consequence for stage 3c (BF16):** only the convolution and GEMM part (~60 %) runs on tensor cores. BatchNorm and
   the element-wise ~40 % are memory-bound and gain at most from fewer bytes, so the BF16 speed-up must stay well below 2×.
   That's the input for the "why ~1.8× and not 2×" analysis. BatchNorm + element-wise are also what `torch.compile`
   (stage 4b) fuses.
5. **In FP32 the GPU, not kernel launching, limits the compute phase.** `nsys_cuda_kern_exec_sum.csv`: each launch costs
   ~20 µs of CPU (676 launches ≈ 14 ms per step), and kernels sit in the queue for up to ~570 ms before they run: the
   CPU has queued the whole step long before the GPU gets to it. So reducing launch overhead (compile, CUDA graphs) can't
   help at this stage. It only starts to matter once BF16 makes the kernels short (3c → 4b).
6. **FP32 everywhere.** *Tensor Active* is flat 0 and the kernel names say single precision (`scudnn`, `sgemm`,
   `<float>`). Confirmed per kernel by Nsight Compute (tensor pipe %).
7. **Memory:** 6.3 GiB of 8 GiB in use at batch 64 (*Memory Usage* row), consistent with the max-batch study (80 fits).

Pitfall: the NVTX projection of `bwd` is ~0 (`nsys_nvtx_gpu_proj_sum.csv`), because PyTorch's autograd thread launches
the backward kernels, not the main thread that opened `bwd`. Take backward GPU time from the stream rows or by
subtraction, as in point 4.

## Top kernels (→ Nsight Compute)

| Time % | per step | Kernel | ncu regex |
|---|---|---|---|
| 8.9 | 15 | `void wgrad_alg0_engine<float, …>` (conv weight gradient, backward) | `wgrad_alg0_engine` |
| 8.2 | 33 | `vectorized_elementwise_kernel<…CUDAFunctor_add<float>…>` (residual adds, gradient accumulation) | `CUDAFunctor_add` |
| 8.1 | 20 | `void cudnn::detail::dgrad_engine<float, …>` (conv input gradient, backward) | `dgrad_engine` |
| 7.4 | 33 | `_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1` (conv forward, FP32 SIMT) | `ampere_scudnn` |
| 7.1 | 49 | `vectorized_elementwise_kernel<…BinaryFunctor<float…>…>` | |

## Screenshots

- [ ] `timeline_2steps.png`
- [ ] `kernels_top10.png`
- [ ] `load_gap.png`: one step zoomed so the main-thread `load` range sits over the empty CUDA HW row
