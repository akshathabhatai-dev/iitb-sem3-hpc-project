# Plan — Project 1 (+ Project 5 data pipeline): DL-training performance optimisation on an 8 GB laptop GPU

## Context

The capstone grades *measured HPC improvement*, not a working model. All five common expectations must be met: (1) working baseline, (2) profiler-identified bottlenecks, (3) ≥2 HPC optimisations, (4) quantified benchmarks, (5) reproducible code + plots + concise report. Following `docs/HPC-Capstone-Project-Analysis.md`, we do **Project 1** with **Project 5's data-loader work as the first optimisation axis** (Lec 5: fix the data path before touching the math). Constraints: 2 people, ~6 days, Python only, one laptop GPU. The repo is greenfield (only `docs/`).

Inspecting this machine changed several assumptions in the analysis doc:

| Finding on this machine | Consequence for the plan |
|---|---|
| At inspection the laptop was on **battery**: GPU enforced power limit **30 W** (max 50 W); clock-event flags = SW power cap + SW thermal slowdown even at idle; Windows power mode = Balanced | Benchmarks only on AC in a fixed power mode — harness pre-flight refuses otherwise. Spec-sheet peaks don't apply to a 30–50 W part → measure an **empirical roofline** |
| `power.draw` read 588 W at idle | Power sensor untrustworthy → validate under load before reporting any energy metric |
| PCIe Gen4 ×8 (15.75 GB/s theoretical per direction) | Ceiling for the H2D analysis |
| C: and D: are partitions of **one** NVMe; 64 GB RAM | "NVMe vs RAM-disk" is meaningless and the dataset sits in the page cache after epoch 1 → storage tier is studied as **cold vs warm cache** (flush standby list with Sysinternals RAMMap) |
| Core Ultra 9 185H = 6 P + 8 E + 2 LP-E cores (22 threads) | Expect worker/thread scaling to knee near the P-core count — explain via hybrid-core load imbalance |
| No PyTorch, no Nsight Systems/Compute; `python` is the Store stub; conda present, uv absent | Step 0 builds a **uv** env and installs Nsight |
| **DALI is Linux-only** (Windows only via WSL2) | Analysis doc's DALI step is replaced by nvJPEG GPU decode (torchvision) as a stretch item |
| `torch.compile` on Windows needs `triton-windows` (torch 2.14 ↔ triton-windows 3.8); Win32 long paths disabled; WDDM driver model | Day-1 smoke test + fallback ladder; WDDM launch overhead makes CUDA graphs relevant |
| PyTorch lets cuDNN convolutions use **TF32 by default** | A "plain FP32" ResNet baseline isn't FP32 — force `ieee` explicitly |
| Windows CUDA "sysmem fallback" can silently spill VRAM into system RAM | Must be disabled, or batch-size/OOM results are invalid |

## Decisions (adopted — flag any you disagree with)

1. **Platform/env:** native Windows 11; **uv** project, Python 3.12, `uv.lock`; PyTorch 2.14 CUDA wheels via an explicit PyTorch index in `[tool.uv.sources]`; `triton-windows<3.9`. Conda fallback: `uv export` → `pip install -r` into `conda create -n hpc python=3.12`.
2. **Two workloads with different arithmetic intensity:**
   - **ResNet-50** (torchvision, *from scratch*, 10 classes) on **Imagenette2 full-size** (fast.ai `imagenette2.tgz`, 9,469 train / 3,925 val, large JPEGs → decode-heavy). From scratch because ImageNet-pretrained weights already know these 10 classes, which would make the convergence check vacuous.
   - **BERT-base-uncased** fine-tuned on **SST-2** (`nyu-mll/glue`, 67k train / 872 val). A different bottleneck class: wasted compute on padding, not starvation.
3. **Fixed batch size per ladder** (largest multiple of 8 that fits ieee FP32 — expect 32–48 for ResNet-50; 32 for BERT). Memory gains are measured separately in a max-batch study.
4. **Data optimisations measured two ways:** loader-only *supply* (img/s, no training) and end-to-end. Once the loader stops limiting FP32 training, further loader gains stay invisible until compute gets faster (Amdahl) — the data × compute matrix in Step 4 shows this explicitly.
5. **Gated execution:** I run Step 0 + Step 1, then stop for review; likewise after Steps 2 and 3.

## First actions after approval

1. Copy this plan verbatim to `docs/plan/2026-10-18-project1-training-optimisation.md`.
2. Create `CLAUDE.md` at the repo root with the rule: *every approved plan is saved to `docs/plan/` as `YYYY-MM-DD-<slug>.md` before implementation starts*, plus a pointer to the current plan. Env/run conventions are appended in Step 0 once they exist.

## Expectation → evidence map

| # | Expectation | Met in | Evidence |
|---|---|---|---|
| 1 | Working baseline | Step 1 | Deliberately naive configs for both models, documented as such; convergence references (2 seeds) |
| 2 | Bottlenecks via profiling | Step 1 (before), Step 4 (after), spot checks after each rung | Stall-attribution ladder; torch.profiler + HTA idle breakdown; nsys timeline with NVTX; ncu tensor-pipe/roofline; py-spy loader flamegraph. On one GPU, "communication" = PCIe H2D and the CPU→GPU launch path — both measured |
| 3 | ≥2 HPC optimisations | Steps 2–3 | Four primary: parallel data pipeline · mixed precision on tensor cores · memory layout (NHWC) · kernel fusion / launch-overhead reduction. Plus secondary rungs |
| 4 | Quantified benchmarks | Every step (one harness); final campaign in Step 4 | Median + p5/p95 over 5 interleaved repeats; cumulative ladder, leave-one-out, data × compute matrix; time-to-accuracy |
| 5 | Reproducible code, plots, report | Step 0 → Step 5 | `uv.lock`, one config file per rung, per-row run manifest, one command regenerates all tables/figures, git tag per milestone |

## Repository layout (new)

```
pyproject.toml  uv.lock  .python-version  README.md  CLAUDE.md  .gitignore
configs/{resnet50,bert}/*.toml     one file per ladder rung (inherits base.toml)
hpc/
  env.py         pre-flight checks + environment fingerprint
  telemetry.py   NVML sampler thread @5 Hz (SM/mem clocks, temp, power, util, clock-event reasons) + psutil CPU/disk
  timing.py      host data-wait timer, CUDA-event phase timers (h2d/fwd/bwd/opt), NVTX ranges
  precision.py   ieee-FP32 / TF32 / BF16 / FP16+GradScaler via the fp32_precision API (never mixed with allow_tf32)
  data/vision.py naive PIL ImageFolder → tuned DataLoader → stream prefetcher → uint8 + GPU normalise → shards → GPU decode; synthetic modes
  data/text.py   on-the-fly tokenise + pad-128 → pre-tokenised → dynamic padding (×8) → length buckets
  models.py      ResNet-50, BERT (eager vs SDPA attention), channels_last, compile wrapper
  train.py       one loop; mode = bench (fixed steps) | converge (epochs + eval + time-to-accuracy)
  bench.py       runner: warmup discard, interleaved repeats, cooldown gate, resumable → results/raw/*.csv
tools/
  prepare_data.py  mb_roofline.py  mb_pcie.py  mb_decode.py  mb_loader.py  mb_cpu_threads.py
  profile_torch.py  profile_nsys.ps1  profile_ncu.ps1  cold_cache_run.ps1 (admin; RAMMap -Et)
analysis/  tables.py  plots.py        every table/figure from results CSVs
results/{raw,summary,profiles,figures,notes}/   CSVs + notes committed; large traces git-ignored, listed in a manifest
report/
```

## Measurement protocol (every run)

- **Pre-flight gate:** AC power; enforced GPU power limit = reference captured in Step 0; power mode Best performance; no other GPU process; GPU temp below cooldown threshold. One experiment on the machine at a time (the loader is CPU-bound — anything else running contaminates it).
- **Fresh process per run**, fixed seed; warmup discarded until step time stabilises (covers cuDNN autotune and compile); ~200 measured steps.
- **Non-perturbing timing:** host timer around `next(loader)` = data-wait; CUDA events per phase, read back after the run; throughput from total wall time with one final sync. No per-step `synchronize()` — except the naive baseline's per-step `loss.item()`, which is removed as an explicit rung.
- **5 repeats, configs interleaved round-robin** (A B C A B C…) so thermal drift spreads evenly; report median, p5/p95, CV; rerun if CV > ~3–5 %.
- **Every CSV row** carries git SHA + dirty flag, config hash, torch/CUDA/cuDNN/triton/driver versions, effective precision flags, pre-flight snapshot, telemetry summary (incl. % of time throttled).
- **Metrics:** img/s or useful-tokens/s · step time p5/p50/p95 · data-wait fraction · GPU busy % (NVML) *and* SM/tensor-active (nsys GPU metrics / ncu) — NVML "util" only means "a kernel was running" · CPU % · disk MB/s · peak VRAM (allocated/reserved) · achieved TFLOPS (`torch.utils.flop_counter.FlopCounterMode`) as % of the *measured* peak · kernels per step · time-to-accuracy.

## Step 0 — Setup and machine characterisation (Day 1 AM)

- **You** (in parallel, see *Manual actions*): AC + power mode, NVIDIA Control Panel settings, Nsight installs.
- **Me:** install uv; `pyproject.toml` with the PyTorch CUDA index + deps (torchvision, transformers, datasets, webdataset, nvidia-ml-py, psutil, pandas, matplotlib, HolisticTraceAnalysis, py-spy); `uv lock`; `git init`; harness (`env.py`, `telemetry.py`, `timing.py`, `bench.py`).
- **Smoke tests** (`uv run python -m hpc.env --check`): CUDA + BF16 matmul; `torch.compile` on a tiny CNN and a tiny transformer; NVTX visible in a 5 s nsys capture; ncu reads counters on one kernel; `decode_jpeg(device="cuda")` (stretch feasibility); power reading plausible under a GEMM load.
- **Machine model** (→ `results/raw/machine_*.csv`): empirical roofline ceilings (GEMM TFLOPS for ieee-FP32/TF32/BF16/FP16, DRAM GB/s, ridge points); PCIe H2D/D2H vs size, pinned vs pageable, α + β·n fit (the Lec 14 cost model applied to PCIe); JPEG decode cost per image (PIL vs torchvision; full-size vs pre-resized).
- **Data:** Imagenette2 full-size (as ImageFolder JPEGs), SST-2, bert-base weights.
- **Exit:** smoke tests green; reference power limit recorded; ceilings measured.

## Step 1 — Baselines + baseline profiling (Day 1 PM – Day 2) → checkpoint

**Baselines (naive on purpose):**
- *ResNet-50:* PIL ImageFolder; RandomResizedCrop/flip/ToTensor/Normalize on CPU in float32; `num_workers=0`; pageable memory, synchronous H2D; matmul **and** cuDNN conv forced to `ieee`; NCHW; eager; `cudnn.benchmark=False`; `loss.item()` every step; standard SGD.
- *BERT:* tokenise in `__getitem__`, pad to 128; `num_workers=0`; `ieee` FP32; eager attention; `.item()` every step; AdamW.
- Find the max ieee-FP32 batch → fix the ablation batch size.
- Convergence references: ResNet-50 ~16 epochs × 2 seeds (seed-noise band), BERT 2 epochs × 2 seeds; accuracy vs epoch *and* vs wall-clock; time-to-accuracy target fixed here (~95 % of baseline final accuracy).
- CPU thread scaling (ResNet-50 fwd+bwd on CPU, 1→22 threads, Amdahl fit, P/E-core knee): covers the "CPU multithreading" wording of the Project 1 objective; time-boxed to ~2 h.

**Profiling (three independent tools must agree):**
- **Stall-attribution ladder** (method from Mohan et al., *Analyzing and Mitigating Data Stalls in DNN Training*, VLDB 2021): S0 synthetic batch resident on GPU (compute ceiling) → S1 synthetic batch in host memory + H2D (pageable vs pinned) → S2 real data, warm cache → S3 real data, cold cache. Throughput deltas split step time into compute / transfer / CPU prep / storage fetch — this is how we tell disk vs decode vs H2D apart.
- **torch.profiler** (wait/warmup/active schedule) → Perfetto trace, top-kernel/op tables, **HTA** temporal + idle-time breakdown (host-wait vs kernel-wait).
- **nsys** with NVTX ranges `load / h2d / fwd / bwd / opt`, capture limited to steady-state steps (`cudaProfilerApi` range), cuDNN/cuBLAS trace, GPU-metrics sampling if available → timeline screenshots + `nsys stats` tables.
- **ncu** on one steady-state step (NVTX-filtered), top-k kernels with `--set full`: tensor-pipe utilisation must read ≈0 in ieee FP32 (proves the baseline really is FP32); occupancy, DRAM throughput, roofline placement. ncu locks clocks to base → used for ratios, never for durations.
- **py-spy** flamegraph of loader workers (decode vs resize vs to-tensor).
- **BERT:** padded-token fraction and useful-vs-padded tokens/s.

**Deliverable:** `results/notes/step1_baseline.md` (numbers + bottleneck verdict), tag `v0-baseline`. **Stop for review** — reprioritise Steps 2–3 from what the profilers actually show.

## Step 2 — Data-pipeline optimisations (Day 3) → checkpoint

Cumulative rungs, each measured as loader-only supply *and* end-to-end; the stall attribution is re-run at the end.

| Rung | ResNet-50 change | Project 5 technique |
|---|---|---|
| D1 | `num_workers` sweep 1→20 to the knee; `persistent_workers` (Windows *spawns* workers — measure the epoch-boundary stall with/without) | multiprocessing |
| D2 | `pin_memory` + `non_blocking`; `prefetch_factor` sweep; side-CUDA-stream prefetcher so H2D overlaps compute (visible in nsys) | prefetching |
| D3 | Ship uint8, cast + normalise on GPU → 4× fewer H2D bytes, less CPU per image | data movement |
| D4 | Offline pre-resize (short side ~256) packed into WebDataset tar shards → far fewer file opens, sequential parallel reads; cold vs warm cache. Changes source resolution → convergence re-checked | parallel I/O + caching |
| D5 *(stretch)* | nvJPEG GPU decode, batched (`torchvision.io.decode_jpeg(device="cuda")`) — frees CPU | offload |

BERT: B1 pre-tokenise once (batched fast tokenizer, cached Arrow) → B2 dynamic padding with `pad_to_multiple_of=8` (tensor-core alignment, Lec 3) → B3 length-bucketed batches (few static shapes, compile-friendly; convergence re-checked).

Key plot: **supply vs demand** — loader img/s vs workers (Amdahl fit) overlaid with the GPU's consumption rate for each compute config.

**Deliverable:** `results/notes/step2_data.md`, tag `v1-data`. **Stop for review.**

## Step 3 — Compute optimisations (Day 4) → checkpoint

One rung at a time on top of the tuned loader; quick re-profile after each (timers + torch.profiler summary; nsys/ncu where they are the evidence).

| Rung | ResNet-50 | BERT | Profiler evidence |
|---|---|---|---|
| C1 | `cudnn.benchmark`; drop per-step `.item()` sync | drop sync | sync calls vanish from the nsys CUDA-API row |
| C2 | TF32 | TF32 | tensor pipe > 0 in ncu |
| C3 | BF16 autocast | BF16 autocast | tensor-pipe %, halved bytes on element-wise kernels |
| C4 | `channels_last` | SDPA fused attention | NCHW↔NHWC transpose kernels disappear / attention fused |
| C5 | `torch.compile` (default → max-autotune with CUDA graphs) | same | kernels/step and launch gaps drop; compile time + break-even step count reported |
| C6 | fused optimizer | fused AdamW | optimizer kernels collapse |

Optional: FP16 + GradScaler, to quantify loss-scaling overhead against BF16.

Also in this step:
- **"Why ~1.8× and not 2×?" (Lec 3):** Amdahl decomposition from measured time fractions — tensor-core GEMM/conv, memory-bound element-wise ops, ops autocast keeps in FP32 (softmax, LayerNorm, losses, BN statistics), autocast cast kernels, the FP32 optimizer step, data/launch overhead, plus clock behaviour under the 50 W cap. Predict the speedup, then reconcile it with the measured one.
- Convergence check of BF16 / NHWC / compiled configs against Step 1's seed band.
- If the bottleneck moves back to the loader (expected once compute is ~2–3× faster), re-tune and record the migration.

**Deliverable:** `results/notes/step3_compute.md`, tags `v2-precision`, `v3-layout`, `v4-compile`. **Stop for review.**

## Step 4 — Final campaign, "after" profiling, plots (Day 5)

- **Final suite** (interleaved, 5 repeats, resumable — can run overnight): cumulative ladder per model; leave-one-out from the final config (interactions, e.g. NHWC helps only under BF16); 3 × 3 matrix {naive, tuned, full loader} × {FP32, BF16+NHWC, BF16+NHWC+compile}; max batch and throughput-vs-batch per precision (memory efficiency); final convergence (2 seeds) → time-to-accuracy.
- **"After" profiling** with exactly the Step 1 commands, for side-by-side figures.
- **Must-have figures:** speedup waterfall · stacked step-time breakdown per config · supply vs demand · stall attribution before/after · empirical roofline with kernels before/after · time-to-accuracy · telemetry/variance. **Nice-to-have:** PCIe α/β · CPU thread scaling · BERT padding waste · max batch.
- Tag `v5-final`.

## Step 5 — Report and presentation (Day 6)

10–12 pages: machine model and method → baseline and bottlenecks → data pipeline → compute → final results → **negative results and limitations** (power cap/thermals, Windows spawn cost, page cache, any rung that underperformed, with the reason) → reproducibility appendix. Both of you must be able to defend every number (evaluation is individual). Suggested ownership for the viva: A = vision pipeline (D-ladder, ResNet rungs); B = harness/telemetry/microbenchmarks/profiling + BERT.

## Manual actions (admin/GUI — only you can do these)

1. Plug into AC; Settings → Power mode → **Best performance**; HP thermal profile → Performance (if HP's utility is installed). I'll confirm `enforced.power.limit` rises from 30 W.
2. NVIDIA Control Panel, **run as administrator**: Desktop → *Enable Developer Settings*; Developer → *Manage GPU Performance Counters* → allow all users. Manage 3D settings → *CUDA - Sysmem Fallback Policy* → **Prefer No Sysmem Fallback**.
3. Install **Nsight Systems** and **Nsight Compute** (standalone installers from developer.nvidia.com) and add them to PATH.
4. Download **Sysinternals RAMMap**; cold-cache runs are launched from an elevated terminal via `tools/cold_cache_run.ps1`.
5. Only if compile fails on path length: enable Win32 long paths (admin) and reboot.
6. Approve: uv install, package install (~3 GB download incl. CUDA wheels), ~1.6 GB dataset download.

## Risks and cut order

| Risk | Mitigation |
|---|---|
| `torch.compile` fails on native Windows | Pin `triton-windows` per its torch table; clear Triton/Inductor caches; fallback `backend="cudagraphs"` (no Triton); report as a finding |
| Thermal/power variance | Pre-flight gate, interleaving, cooldown gate, telemetry, CV threshold |
| Untrustworthy power sensor | Validate in Step 0; drop energy metrics if implausible |
| ncu too slow (replays each kernel many times) | One NVTX-filtered step, top-k kernels only |
| Page cache hides disk effects | Explicit cold-cache runs; every result labelled warm/cold |
| nvJPEG GPU decode unstable (beta API) | Stretch only, tested in isolation first |

Cut order if behind schedule: GPU decode → CPU thread scaling → BERT SDPA/compile rungs → leave-one-out → FP16 variant.

## Verification

- **Step 0:** smoke tests pass; a 1-minute baseline bench writes a complete CSV row with telemetry and the pre-flight snapshot.
- **Correctness of every optimisation:** (a) data — same uint8 input through CPU normalise vs GPU normalise gives max-abs-diff < 1e-3; identical label histograms; visual sample grid per loader; (b) numerics — loss after N steps on a fixed batch within tolerance of ieee FP32; (c) convergence — final val accuracy inside the Step 1 seed band.
- **Benchmark validity:** CV under threshold; throttled-time % reported; pre-flight snapshot in every row.
- **Reproducibility:** fresh clone → `uv sync --frozen` → `uv run python tools/prepare_data.py` → `uv run python -m hpc.bench --suite final` → `uv run python -m analysis.plots` regenerates every table and figure within noise.
