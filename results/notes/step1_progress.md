# Step 1 — progress note (paused 2026-10-18 ~20:05)

## Done

**Step 0 (committed f0b1597):** env, harness, machine model.
- Empirical roofline at the 50 W cap: FP32 8.95 · TF32 22.3 · BF16 43.5 · FP16 41.9 TFLOPS; DRAM 227 GB/s.
- PCIe H2D: pinned 12.3 GB/s (α 18 µs), pageable 10.5 GB/s; theoretical 15.75.
- Decode, one core: decode+augment+normalise 3.25 ms/img (309 img/s/core); CPU normalise alone is 1.26 ms of that.
- Thermal: power-capped from t≈10 s, no thermal decay (sustained/burst 1.02) → protocol: 45 s plateau warmup, 60 s window, no cooldown.
- Max batch FP32: ResNet-50 80 (using 64), BERT 64 (using 32).

**Step 1 benchmarks (suites `step1_baseline`, `step1_replay`; 3 repeats, CV ≤ 2.1 %):**

| config | throughput | step | data-wait | GPU power limit |
|---|---|---|---|---|
| ResNet-50 naive (warm cache) | 80.1 img/s | 796 ms | 27 % | 39.8 W |
| ResNet-50 S0 real batch on GPU | 118.4 img/s | 541 ms | 0 | 49.8 W |
| ResNet-50 S1 + H2D (pageable) | 116.9 img/s | 548 ms | 0 | 49.9 W |
| ResNet-50 naive, 1 intra-op thread (diag) | 83.4 img/s | 774 ms | 30 % | 45.2 W |
| BERT naive (pad 128) | 78.7 seq/s | 407 ms | 1.4 % | 50.0 W |
| BERT S0 real batch on GPU | 79.6 seq/s | 402 ms | 0 | 50.0 W |
| BERT S0′ random synthetic batch | 76.6 seq/s | 418 ms | 0 | 50.0 W |

ResNet naive 796 ms = compute 541 (68 %) + H2D 7 (0.9 %) + Dynamic-Boost GPU slowdown 31 (3.8 %) + data wait 217 (27 %).

**Profiling done:** torch.profiler + HTA for both naive baselines (`results/profiles/baseline/`):
ResNet GPU idle 28.8 %, 96 % of it host-wait (agrees with our 27 % data-wait); BERT idle 4.7 %.
Kernels are `ampere_sgemm_*` (FP32 SIMT, no tensor cores) — baseline is genuinely IEEE FP32.

## Findings so far (for the report)

1. Naive ResNet loader costs 27 % of each step; H2D is negligible (0.9 %) — the bottleneck is CPU decode/augment, not PCIe.
2. **Dynamic Boost couples CPU load to GPU speed**: during naive loading the GPU limit drops 50 → 40 W, clock 1800 → 1660 MHz, GPU step +5.6 %.
3. **OpenMP spin**: in-process transforms keep 16 intra-op threads spinning (109 ms CPU per image vs 4 ms real work). Pinning to 1 thread: CPU/image ÷9, GPU limit back to 45 W, +4 % throughput.
4. **Data-dependent power under a cap**: random synthetic BERT batches run 3.9 % slower than a replayed real batch (clock 1469 vs 1579 MHz). Real SST-2 batches are mostly [PAD]. Synthetic data is not a neutral ceiling on a power-capped GPU → stall ladder uses replayed real batches.
5. BERT is not input-bound (loader 1.1 %); its waste is padding (to quantify).

## Remaining in Step 1

**Superseded (2026-10-19): follow [docs/RUNBOOK.md](../../docs/RUNBOOK.md) §1.** The list below is kept for history; the per-tool `.ps1` wrappers it names were replaced by `tools/profile.py`.

1. `.\tools\profile_nsys.ps1 -Config configs/resnet50/r0_naive.toml` (and bert/b0_naive) — check nsys follows the uv venv launcher's child process.
2. `.\tools\profile_ncu.ps1` on the top-3 kernels from the nsys table (needs GPU counters enabled for all users).
3. `.\tools\profile_pyspy.ps1 -Config configs/resnet50/r0_naive.toml`.
4. `uv run python -m tools.mb_cpu_threads` (~15 min).
5. BERT padding-waste numbers (SST-2 length distribution).
6. Convergence references, unattended (~2 h): `hpc.train --mode converge` for `resnet50/r0_naive` (5 epochs) and `bert/b0_naive` (3 epochs).
7. Cold-cache S3 — user, elevated PowerShell: `.\tools\cold_cache_run.ps1 -Config configs/resnet50/r0_naive.toml -RamMap <path>\RAMMap64.exe`.
8. Figures `uv run python -m analysis.plots step1`, write `step1_baseline.md`, tag `v0-baseline`, review checkpoint.
