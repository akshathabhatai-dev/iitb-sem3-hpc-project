# Plan — Project 1 (+ Project 5 data pipeline): DL-training performance optimisation on an 8 GB laptop GPU

## Context

The capstone grades *measured HPC improvement*, not a working model. All five common expectations must be met: (1) working baseline, (2) profiler-identified bottlenecks, (3) ≥2 HPC optimisations, (4) quantified benchmarks, (5) reproducible code + plots + concise report. Per `docs/HPC-Capstone-Project-Analysis.md` we do **Project 1** with **Project 5's data-loader work as the first optimisation axis** (Lec 5: fix the data path before touching the math). `docs/HPC-Capstone-Runtime-Estimates.md` supplies the run protocol and time budget. Constraints: 2 people, ~6 days, Python only, one laptop GPU. The repo is greenfield (only `docs/`).

### What inspecting this machine changed

| Finding | Consequence |
|---|---|
| On **battery** at inspection: GPU enforced power limit **30 W**; `power.max_limit` **50 W** (the runtime doc assumed 60–80 W); clock-event flags = SW power cap + SW thermal slowdown even at idle; power mode Balanced | Benchmarks only on AC in a fixed power mode — pre-flight refuses otherwise. Expect throughput at the low end of the runtime doc's ranges; Step 0 re-baselines them. Spec-sheet peaks don't apply → measure an **empirical roofline** |
| `power.draw` read 588 W at idle | Power sensor untrustworthy → validate under load before reporting any energy metric |
| PCIe Gen4 ×8 (15.75 GB/s per direction) | Ceiling for the H2D analysis |
| C: and D: are partitions of **one** NVMe; 64 GB RAM | Food-101 (5 GB) sits in the page cache after one pass → storage studied as tiers: cold NVMe / warm page cache / in-memory (the runtime doc's "gotcha") |
| Ultra 9 185H = 6 P + 8 E + 2 LP-E cores; CPU turbo (PL2) typically decays to sustained power (PL1) within a minute | Worker scaling should knee near the P-core count; CPU-bound loader runs also need warmup to plateau |
| No PyTorch, no Nsight Systems/Compute; `python` is the Store stub; conda present, uv absent | Step 0 builds a **uv** env; you install Nsight |
| **DALI is Linux-only** (Windows only via WSL2) | The runtime doc's DALI rung becomes nvJPEG GPU decode via torchvision (stretch) |
| `torch.compile` needs `triton-windows` (torch 2.14 ↔ 3.8). Its README says GPU compile needs no C++ compiler (TinyCC bundled); the runtime doc expects `cl.exe`. Long paths off; the project path contains spaces; WDDM driver | Day-1 compile smoke test decides; compiler caches on a space-free path; fallback ladder defined |
| PyTorch lets cuDNN convolutions use **TF32 by default** | An "FP32" ResNet baseline must force `ieee` explicitly |
| Windows CUDA "sysmem fallback" can silently spill VRAM into system RAM | Must be disabled, or OOM/batch-size results are invalid |
| The runtime doc's bs=96 for ResNet-50 should fit only under BF16 — FP32 at 96 almost certainly exceeds 8 GB | Fixed ablation batch = largest multiple of 8 that fits FP32 (expect ~48); bs=96 lives in the max-batch study |

## Decisions (adopted — flag any you disagree with)

1. **Env:** native Windows 11; **uv** project (Python 3.12, `uv.lock`); PyTorch 2.14 CUDA wheels via an explicit PyTorch index in `[tool.uv.sources]`; `triton-windows<3.9`. Conda fallback: `uv export` → `pip install -r` into `conda create -n hpc python=3.12`.
2. **Workloads (as in both docs):**
   - ImageNet-pretrained **ResNet-50** (timm `resnet50.a1_in1k`) fine-tuned on **Food-101** (original ETH tarball → 101k per-file JPEGs; 75,750 train / 25,250 test). Conv-dominated, decode-heavy. Food-101's classes are mostly not ImageNet classes, so fine-tuning convergence is a meaningful check.
   - **BERT-base-uncased** on **SST-2** (`nyu-mll/glue`, seq 128, bs 32). GEMM-dominated; its distinct bottleneck class is wasted compute on padding, not starvation.
3. **Fixed batch size per ladder** (largest multiple of 8 that fits ieee FP32); memory gains are measured separately in a max-batch study.
4. **Data rungs measured three ways:** loader-only supply (img/s), CPU core-seconds per image, and end-to-end. Once the loader stops limiting FP32 training, further loader gains show up as freed CPU rather than speed until compute gets faster (Amdahl) — the data × compute matrix in Step 4 shows this explicitly.
5. **BERT compute rungs run at fixed pad-128 shapes** (clean isolation, compile/CUDA-graph friendly, comparable with the runtime doc's table). Dynamic padding/bucketing is measured separately and combined at the end.
6. **Gated execution:** I run Steps 0–1, then stop for review; likewise after Steps 2 and 3.

## First actions after approval

1. Copy this plan verbatim to `docs/plan/2026-10-18-project1-training-optimisation.md`.
2. Create root `CLAUDE.md` with the rule: *every approved plan is saved to `docs/plan/` as `YYYY-MM-DD-<slug>.md` before implementation starts*, plus a pointer to the current plan. Env/run conventions get appended in Step 0 once they exist.

## Expectation → evidence map

| # | Expectation | Met in | Evidence |
|---|---|---|---|
| 1 | Working baseline | Step 1 | Deliberately naive configs for both models, documented as such; convergence reference runs |
| 2 | Bottlenecks via profiling | Step 1 (before), Step 4 (after), spot checks after each rung | Stall-attribution ladder; torch.profiler + HTA idle breakdown; nsys timeline with NVTX; targeted ncu (tensor pipe, roofline); py-spy loader flamegraph. On one GPU, "communication" = PCIe H2D and the CPU→GPU launch path — both measured |
| 3 | ≥2 HPC optimisations | Steps 2–3 | Four primary: parallel data pipeline · mixed precision on tensor cores · memory layout (NHWC) · kernel fusion / launch-overhead reduction. Plus secondary rungs |
| 4 | Quantified benchmarks | Every step (one harness); final campaign in Step 4 | Median + p5/p95 over 5 interleaved repeats; cumulative ladder, leave-one-out, data × compute matrix; time-to-accuracy |
| 5 | Reproducible code, plots, report | Step 0 → Step 5 | `uv.lock`, one config file per rung, per-row run manifest, one command regenerates all tables/figures, git tag per milestone |

## Repository layout (new)

```
pyproject.toml  uv.lock  .python-version  README.md  CLAUDE.md  .gitignore
configs/{resnet50,bert}/*.toml     one file per ladder rung (inherits base.toml)
hpc/
  env.py         pre-flight checks + environment fingerprint
  telemetry.py   NVML sampler thread @5 Hz (SM/mem clocks, temp, power, enforced power limit, util, clock-event reasons) + psutil CPU/disk
  timing.py      host data-wait timer, CUDA-event phase timers (h2d/fwd/bwd/opt), NVTX ranges
  precision.py   ieee-FP32 / TF32 / BF16 / FP16+GradScaler via the fp32_precision API (never mixed with allow_tf32)
  data/vision.py naive PIL per-file loader → tuned DataLoader → stream prefetcher → uint8 + GPU normalise → shards → GPU decode; synthetic + in-memory modes
  data/text.py   on-the-fly tokenise + pad-128 → pre-tokenised → dynamic padding (×8) → length buckets
  models.py      ResNet-50, BERT (eager vs SDPA attention), channels_last, compile wrapper
  train.py       one loop; mode = bench (thermal protocol) | converge (epochs + eval + time-to-accuracy)
  bench.py       runner: interleaved repeats, cooldown gate, resumable → results/raw/*.csv
tools/
  prepare_data.py  mb_roofline.py  mb_pcie.py  mb_decode.py  mb_loader.py  mb_thermal.py  mb_cpu_threads.py
  profile_torch.py  profile_nsys.ps1  profile_ncu.ps1  cold_cache_run.ps1 (admin; RAMMap -Et)
analysis/  tables.py  plots.py        every table/figure from results CSVs
results/{raw,summary,profiles,figures,notes}/   CSVs + notes committed; large traces git-ignored, listed in a manifest
report/
```

## Measurement protocol (every run)

- **Pre-flight gate:** AC power; enforced GPU power limit = reference captured in Step 0; power mode Best performance; no other GPU process; GPU temp below the cooldown threshold. One experiment on the machine at a time (the loader is CPU-bound — anything else running contaminates it). The enforced power limit is also logged continuously: if the laptop uses Dynamic Boost, heavy loader CPU load can shift power away from the GPU.
- **Thermal protocol (from the runtime doc, validated in Step 0):** warmup until SM clock and temperature plateau (≥ 90 s; also covers cuDNN autotune and compile) → timed window of 60–90 s with ≥ 100 steps → cooldown gate (≤ 60 s) → next repeat. About 3.5–4 min per repeat regardless of config. If Step 0 shows a warm start plateaus in ≲ 30 s, the cooldown is dropped (~2–2.5 min per repeat).
- **Compile cost excluded from timing:** Inductor/Triton caches persisted (`TORCHINDUCTOR_CACHE_DIR`) on a space-free path; cold-compile time reported separately (2–6 min default, 10–25 min max-autotune per the runtime doc) with a break-even step count.
- **Non-perturbing timing:** host timer around `next(loader)` = data-wait; CUDA events per phase, read back after the window; throughput from window wall time with one final sync. No per-step `synchronize()` — except the naive baseline's per-step `loss.item()`, which is removed as an explicit rung.
- **Repeats:** 5 interleaved round-robin (A B C A B C…) for headline numbers, 3 while exploring; report median, p5/p95, CV; rerun if CV > ~3–5 %.
- **Every CSV row** carries git SHA + dirty flag, config hash, torch/CUDA/cuDNN/triton/driver versions, effective precision flags, pre-flight snapshot, telemetry summary (incl. % of time throttled).
- **Metrics:** img/s or useful-tokens/s · step time p5/p50/p95 · data-wait fraction · GPU busy % (NVML) *and* SM/tensor-active (nsys GPU metrics / ncu) — NVML "util" only means "a kernel was running" · CPU % and CPU core-seconds per image · disk MB/s · peak VRAM (allocated/reserved) · achieved TFLOPS (`torch.utils.flop_counter.FlopCounterMode`) as % of the *measured* peak · kernels per step · time-to-accuracy.

## Step 0 — Setup and machine characterisation (Day 1 AM)

- **You** (in parallel, see *Manual actions*): AC + power mode, NVIDIA Control Panel settings, Nsight installs.
- **Me:** install uv; `pyproject.toml` with the PyTorch CUDA index + deps (torchvision, timm, transformers, datasets, webdataset, nvidia-ml-py, psutil, pandas, matplotlib, HolisticTraceAnalysis, py-spy); `uv lock`; `git init`; harness (`env.py`, `telemetry.py`, `timing.py`, `bench.py`).
- **Smoke tests** (`uv run python -m hpc.env --check`): CUDA + BF16 matmul; `torch.compile` on a tiny CNN and a tiny transformer (settles the `cl.exe` question); NVTX visible in a 5 s nsys capture; ncu reads counters on one kernel; `decode_jpeg(device="cuda")` (stretch feasibility); power reading plausible under a GEMM load.
- **Machine model** (→ `results/raw/machine_*.csv`): empirical roofline ceilings (GEMM TFLOPS for ieee-FP32/TF32/BF16/FP16, DRAM GB/s, ridge points); PCIe H2D/D2H vs size, pinned vs pageable, α + β·n fit (the Lec 14 cost model applied to PCIe); JPEG decode cost per image (PIL vs torchvision; full-size vs pre-resized).
- **Thermal characterisation:** ~10 min of sustained ResNet-50 training from cold with 5 Hz telemetry → time-to-plateau, boost vs sustained clocks, throttle reasons. This sets the warmup/cooldown values and becomes a report figure.
- **Re-baseline the runtime doc's throughput table** with three quick configs (naive, FP32 + workers, BF16) and update the time budget.
- **Data:** Food-101 tarball (~5 GB, 8–15 min), SST-2, model weights.
- **Exit:** smoke tests green; reference power limit recorded; protocol constants set; ceilings measured.

## Step 1 — Baselines + baseline profiling (Day 1 PM – Day 2) → checkpoint

**Baselines (naive on purpose):**
- *ResNet-50:* PIL per-file loader; RandomResizedCrop/flip/ToTensor/Normalize on CPU in float32; `num_workers=0`; pageable memory, synchronous H2D; matmul **and** cuDNN conv forced to `ieee`; NCHW; eager; `cudnn.benchmark=False`; `loss.item()` every step; standard SGD. Expected: with no workers plus a per-step sync, loading and compute serialise — Lec 5's 800 ms / 55 % pattern.
- *BERT:* tokenise in `__getitem__`, pad to 128; `num_workers=0`; `ieee` FP32; eager attention; `.item()` every step; AdamW.
- Find the max ieee-FP32 batch → fix the ablation batch size.
- **Convergence references (runtime doc):** naive config once per model — ResNet-50 Food-101 5 epochs (≈ 60–75 min), BERT SST-2 3 epochs (≈ 35–50 min) — run overnight Day 1→2. Per-epoch validation on a fixed 5k test subset, full test set at the end; accuracy vs epoch *and* vs wall-clock; time-to-accuracy target fixed here.
- CPU thread scaling (ResNet-50 fwd+bwd on CPU, 1→22 threads, Amdahl fit, P/E-core knee): covers the "CPU multithreading" wording of the Project 1 objective; time-boxed to ~45 min.

**Profiling (three independent tools must agree):**
- **Stall-attribution ladder** (method from Mohan et al., *Analyzing and Mitigating Data Stalls in DNN Training*, VLDB 2021): S0 synthetic batch resident on GPU (compute ceiling) → S1 synthetic batch in host memory + H2D (pageable vs pinned) → S2 real data, warm cache → S3 real data, cold cache. Throughput deltas split step time into compute / transfer / CPU prep / storage fetch — this is how disk vs decode vs H2D are told apart.
- **torch.profiler** (wait/warmup/active schedule) → Perfetto trace, top-kernel/op tables, **HTA** temporal + idle-time breakdown (host-wait vs kernel-wait).
- **nsys** (~20 steady-state steps via a `cudaProfilerApi` capture range) with NVTX ranges `load / h2d / fwd / bwd / opt`, cuDNN/cuBLAS trace, GPU-metrics sampling if available → timeline screenshots + `nsys stats` tables.
- **ncu, targeted only:** top-3 kernels from the nsys ranking via `--kernel-name regex:` + `--launch-count` — never untargeted `--set full` on a whole step (hours). Tensor-pipe utilisation must read ≈0 in ieee FP32 (proves the baseline really is FP32); occupancy, DRAM throughput, roofline placement. ncu locks clocks to base → used for ratios, never for durations.
- **py-spy** flamegraph of the loader (decode vs resize vs to-tensor).
- **BERT:** padded-token fraction and useful-vs-padded tokens/s.

**Deliverable:** `results/notes/step1_baseline.md` (numbers + bottleneck verdict), tag `v0-baseline`. **Stop for review** — reprioritise Steps 2–3 from what the profilers actually show.

## Step 2 — Data-pipeline optimisations (Day 3) → checkpoint

Cumulative rungs, each measured as supply, CPU-seconds/image *and* end-to-end; the stall attribution is re-run at the end.

| Rung | ResNet-50 change | Project 5 technique |
|---|---|---|
| D1 | `num_workers` sweep 1→20 to the knee; `persistent_workers` (Windows *spawns* workers — measure the epoch-boundary stall with/without) | multiprocessing |
| D2 | `pin_memory` + `non_blocking`; `prefetch_factor` sweep; side-CUDA-stream prefetcher so H2D overlaps compute (visible in nsys) | prefetching |
| D3 | Ship uint8, cast + normalise on GPU → 4× fewer H2D bytes, less CPU per image | data movement |
| D4 | Offline pre-resize (short side ~256) packed into WebDataset tar shards (3–5 min to build with multiprocessing) → far fewer file opens, sequential parallel reads. Changes source resolution → convergence re-checked | parallel I/O |
| D4b | Storage tiers: cold NVMe (RAMMap flush) / warm page cache / in-memory (packed bytes in a shared memory-mapped buffer, no filesystem calls; an ImDisk RAM-disk is optional if you want the literal version) | caching |
| D5 *(stretch)* | nvJPEG GPU decode, batched (`torchvision.io.decode_jpeg(device="cuda")`) — frees CPU | offload |

BERT: B1 pre-tokenise once (batched fast tokenizer, cached Arrow) + workers, still pad-128 → B2 dynamic padding with `pad_to_multiple_of=8` (tensor-core alignment, Lec 3) → B3 length-bucketed batches (few static shapes, compile-friendly). B2/B3 are measured in FP32 here and re-applied in the final config.

Key plot: **supply vs demand** — loader img/s vs workers (Amdahl fit) overlaid with the GPU's consumption rate for each compute config.

**Deliverable:** `results/notes/step2_data.md`, tag `v1-data`. **Stop for review.**

## Step 3 — Compute optimisations (Day 4) → checkpoint

One rung at a time on top of the tuned loader, 3 repeats each; quick re-profile after each (timers + torch.profiler summary; nsys/targeted ncu where they are the evidence).

| Rung | ResNet-50 | BERT (pad-128) | Profiler evidence |
|---|---|---|---|
| C1 | `cudnn.benchmark`; drop per-step `.item()` sync | drop sync | sync calls vanish from the nsys CUDA-API row; ResNet: backward conv kernels change in the nsys kernel summary (generic `wgrad_alg0`/`dgrad` → GEMM-based), backward time down. *Measured 2026-11-16 (RTX 4060 laptop): 1.10x, ~49 of the ~50 ms/step saved from `cudnn.benchmark` in the backward pass, ~1 ms from dropping the sync* |
| C2 | TF32 | TF32 | tensor pipe > 0 in ncu |
| C3 | BF16 autocast | BF16 autocast | tensor-pipe %, halved bytes on element-wise kernels |
| C4 | `channels_last` | SDPA fused attention | NCHW↔NHWC transpose kernels disappear / attention fused |
| C5 | `torch.compile` (default → max-autotune with CUDA graphs) | same | kernels/step and launch gaps drop; compile time + break-even step count |
| C6 | fused optimizer | fused AdamW | optimizer kernels collapse |

Optional: FP16 + GradScaler, to quantify loss-scaling overhead against BF16.

Also in this step:
- **"Why ~1.8× and not 2×?" (Lec 3):** Amdahl decomposition from measured time fractions — tensor-core GEMM/conv, memory-bound element-wise ops, ops autocast keeps in FP32 (softmax, LayerNorm, losses, BN statistics), autocast cast kernels, the FP32 optimizer step, data/launch overhead, plus clock behaviour under the 50 W cap. Predict the speedup, then reconcile it with the measured one.
- Spot convergence check of the BF16 + compile config (optimised run ≈ 15–20 min ResNet, 11–15 min BERT).
- If the bottleneck moves back to the loader (plausible once compute is ~2–3× faster), re-tune and record the migration.

**Deliverable:** `results/notes/step3_compute.md`, tags `v2-precision`, `v3-layout`, `v4-compile`. **Stop for review.**

## Step 4 — Final campaign, "after" profiling, plots (Day 5)

- **Final suite** (one interleaved, resumable overnight run, Night 4→5):
  - *Tier A — 5 repeats (headline ladder, ≈ the runtime doc's 12 configs, ≈ 3.5 h):* ResNet-50 naive → workers → pinned/prefetch/stream/uint8 → pre-resized shards → BF16 (+TF32, autotune, no sync) → `channels_last` → compile (+fused optimizer) [→ GPU decode if it made it]. BERT naive → pre-tokenised + workers → BF16 (+TF32) → SDPA + compile (+fused AdamW) → + length buckets.
  - *Tier B — 3 repeats (≈ 2.5 h):* isolated fine rungs bundled in tier A (TF32 alone, autotune/no-sync, uint8 alone, fused optimizer, SDPA alone, FP16 variant); leave-one-out from the final config (interactions, e.g. NHWC helps only under BF16); off-ladder cells of the 3 × 3 matrix {naive, tuned, full loader} × {FP32, BF16+NHWC, BF16+NHWC+compile}; max batch and throughput-vs-batch per precision.
- **Final convergence:** final config × 2 seeds per model (≈ 1 h) → time-to-accuracy vs the naive reference.
- **"After" profiling** with exactly the Step 1 commands, for side-by-side figures.
- **Must-have figures:** speedup waterfall · stacked step-time breakdown per config · supply vs demand · stall attribution before/after · empirical roofline with kernels before/after · time-to-accuracy · thermal/variance. **Nice-to-have:** PCIe α/β · storage tiers · CPU thread scaling · BERT padding waste · max batch.
- Tag `v5-final`.

## Step 5 — Report and presentation (Day 6)

10–12 pages: machine model and method → baseline and bottlenecks → data pipeline → compute → final results → **negative results and limitations** (power cap/thermals, Windows spawn cost, page cache, any rung that underperformed, with the reason) → reproducibility appendix. Both of you must be able to defend every number (evaluation is individual). Suggested ownership for the viva: A = vision pipeline (D-ladder, ResNet rungs); B = harness/telemetry/microbenchmarks/profiling + BERT.

## Machine-time budget

Planning numbers from the runtime doc (≈ 3.5–4 min per measured repeat; captures 2–8 min each).

| Step | Attended | Unattended |
|---|---|---|
| 0 | ~1.5 h (smoke + first compile, microbenchmarks, thermal run, re-baseline, downloads) | — |
| 1 | ~2.5 h (baseline benches, max-batch, stall ladder incl. cold runs, captures, CPU threads) | ~2 h naive convergence (Night 1) |
| 2 | ~3 h (supply sweeps, rungs, storage tiers, shards, re-profile) | — |
| 3 | ~4 h (rungs, cold max-autotune compiles, targeted ncu, spot convergence) | overflow (Night 3) |
| 4 | ~1.5 h (after-profiling, plots) | ~7 h (final suite ~6 h + final convergence ~1 h, Night 4) |
| **Total** | **≈ 12.5 h** | **≈ 9 h** → **≈ 21 h** |

That is about 2× the runtime doc's 10–12 h. The difference is the stall ladder + storage tiers, fine rungs + tier B, CPU thread scaling, microbenchmarks + thermal characterisation and 2-seed final convergence. The cut order below recovers ~6 h. As the runtime doc says, coding and reading profiler output — not GPU time — remains the real constraint.

## Manual actions (admin/GUI — only you can do these)

1. Plug into AC; Settings → Power mode → **Best performance**; HP thermal profile → Performance (if HP's utility is installed). I'll confirm `enforced.power.limit` rises from 30 W.
2. NVIDIA Control Panel, **run as administrator**: Desktop → *Enable Developer Settings*; Developer → *Manage GPU Performance Counters* → allow all users. Manage 3D settings → *CUDA - Sysmem Fallback Policy* → **Prefer No Sysmem Fallback**.
3. Install **Nsight Systems** and **Nsight Compute** (standalone installers from developer.nvidia.com) and add them to PATH.
4. Download **Sysinternals RAMMap**; cold-cache runs are launched from an elevated terminal via `tools/cold_cache_run.ps1`.
5. Only if the Day-1 compile smoke test asks for it: **Visual Studio Build Tools** (Desktop C++ workload); only if compile fails on path length: enable Win32 long paths (admin) and reboot.
6. Approve: uv install, package install (~3 GB download incl. CUDA wheels), ~5 GB Food-101 download (~13–15 GB disk total incl. shards and caches; D: has 114 GB free).

## Risks and cut order

| Risk | Mitigation |
|---|---|
| `torch.compile` fails on native Windows | Pin `triton-windows` per its torch table; clear Triton/Inductor caches; VS Build Tools if asked; fallback `backend="cudagraphs"` (no Triton); last resort: compile experiments under WSL2 with the baseline re-measured there |
| Project path contains spaces | Compiler caches (and the venv, via `UV_PROJECT_ENVIRONMENT`, if the smoke test complains) on a space-free path |
| Thermal/power variance; Dynamic Boost shifting power to the CPU | Pre-flight gate, plateau warmup, interleaving, cooldown gate, continuous power-limit logging, CV threshold |
| Untrustworthy power sensor | Validate in Step 0; drop energy metrics if implausible |
| ncu runs for hours | Targeted top-3 kernels only, `--launch-count` |
| Page cache hides disk effects | Explicit storage tiers; every result labelled cold/warm/in-memory |
| nvJPEG GPU decode unstable (beta API) | Stretch only, tested in isolation first |

Cut order if behind schedule: GPU decode → CPU thread scaling → tier-B fine rungs (keep the Step 3 numbers) → BERT SDPA/compile rungs → leave-one-out → FP16 variant.

## Verification

- **Step 0:** smoke tests pass; one baseline repeat under the thermal protocol writes a complete CSV row with telemetry and the pre-flight snapshot.
- **Correctness of every optimisation:** (a) data — the same uint8 input through CPU normalise vs GPU normalise gives max-abs-diff < 1e-3; identical label histograms; a visual sample grid per loader; (b) numerics — loss after N steps on a fixed batch within tolerance of ieee FP32; (c) convergence — final accuracy within ±1 pp of the naive FP32 reference (Food-101 top-1, SST-2 accuracy), with the 2-seed spread reported.
- **Benchmark validity:** CV under threshold; throttled-time % reported; pre-flight snapshot in every row.
- **Reproducibility:** fresh clone → `uv sync --frozen` → `uv run python tools/prepare_data.py` → `uv run python -m hpc.bench --suite final` → `uv run python -m analysis.plots` regenerates every table and figure within noise.
