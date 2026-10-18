# Runtime Estimates — Project 1 + 5 (Training Optimisation + Data Pipeline)

*Companion to `HPC-Capstone-Project-Analysis.md`*
*Hardware: Core Ultra 9 185H · 64 GB DDR5-5600 · RTX 3000 Ada Laptop 8 GB · Windows 11*

---

Short answer: **compute is not your bottleneck on this project — coding and debugging is.** Total GPU time across all six days lands around **10–12 hours**, which is why it ranks first.

Here's the breakdown.

## First, define "a run"

Don't benchmark in epochs. Benchmark a **fixed step count** — 20 warmup steps discarded + 200 timed steps — so every config costs the same and repeats are comparable.

Estimated throughput on your RTX 3000 Ada (8 GB, likely 60–80 W in a ZBook Power chassis). Treat these as ±30% until you measure on Day 1:

| Config | ResNet-50 @224, bs=96 | BERT-base, seq128, bs=32 |
|---|---|---|
| Naive: FP32, NCHW, `num_workers=0` | ~80–110 img/s *(loader-capped)* | ~60–90 seq/s |
| Loader fixed, still FP32 NCHW | ~100–140 img/s *(now compute-capped)* | ~70–100 seq/s |
| + AMP/BF16 + TF32 | ~230–300 img/s | ~230–320 seq/s |
| + `channels_last` + `torch.compile` | ~320–450 img/s | ~280–380 seq/s |

So one 200-step timed window:

- **Naive baseline:** ~3.0–4.0 min
- **Fully optimised:** ~0.8–1.0 min

Add ~30 s process startup and model load either way.

## But add thermal discipline, and it costs more

A laptop GPU holds boost clocks for roughly 2–4 minutes, then drops. If you time a 3-minute window you're averaging over a clock ramp-down, and your five "repeats" won't be repeats.

Protocol that actually works: **90 s warmup until temperature plateaus → 60–90 s timed window → 60 s cooldown before the next repeat.** That makes one measured repeat ≈ **3.5–4 min wall-clock regardless of config**, which is the honest number to plan with.

## Full ablation sweep

8 ResNet configs (baseline → workers → pin/prefetch → WebDataset → DALI → AMP → channels_last → compile) + 4 BERT configs, × 5 repeats:

```
12 configs × 5 repeats × ~3.5 min  ≈  3.5 hours
```

**That's one unattended overnight run.** Kick it off before bed on Day 5, wake up to the final dataset. You'll realistically run the full grid three times — a 3-repeat smoke version (~1 h), a mid-week version (~1.5 h), and the final (~3.5 h) — so about **6 hours total** on sweeps.

## Profiling captures

| Tool | Per capture | Notes |
|---|---|---|
| PyTorch Profiler | 2–4 min | Trace export of 3–5 active steps is the slow part, not the run |
| `nsys` | 3–5 min | 2–4× slowdown; capture ~20 steps only. Reports hit 100 MB–1 GB |
| `ncu` **targeted** | 3–8 min | `--kernel-name regex:` + `--launch-count 20` |
| `ncu --set full` **untargeted** | ⚠️ hours | A ResNet-50 step launches 500+ kernels and NCU replays each one |

That last row is the one trap that can eat a day. Never point `ncu --set full` at a whole training step — always pin it to your top-3 kernels from the `nsys` timeline first. Budget **~1.5 h total** for all profiling across the project.

## Convergence / correctness runs

You need these once, to prove optimisations didn't break accuracy:

- **ResNet-50 on Food-101, 5 epochs** (379 k images): naive ≈ **60–75 min** *(do once)*, optimised ≈ **15–20 min**
- **BERT on SST-2, 3 epochs** (201 k seqs): naive ≈ **35–50 min** *(do once)*, optimised ≈ **11–15 min**

~2.5 hours total.

## One-time setup

- Food-101 download (~5 GB): 8–15 min on decent broadband
- WebDataset shard conversion of 75 k JPEGs: 10–20 min single-process, 3–5 min with multiprocessing
- DALI + deps install: ~10 min
- Disk footprint: raw + shards + HF cache ≈ **13–15 GB**. You have 286 GB free. Fine.

---

## One gotcha that will bite you on Project 5

**You have 64 GB of RAM and Food-101 is 5 GB.** After the first pass, Windows caches the entire dataset in the page cache — so your "disk-bound" baseline silently becomes RAM-bound on run 2, and your storage measurements become meaningless.

Don't fight it, **measure it.** Make it a three-tier storage comparison, which is Lec 2's memory hierarchy applied directly:

1. **Cold NVMe** — drop caches between runs (`sync; echo 3 > /proc/sys/vm/drop_caches` under WSL, or RAMMap's Empty Standby List on Windows)
2. **Warm NVMe** — page-cache-resident, i.e. what you get by default on run 2+
3. **RAM-disk** — explicit tmpfs / ImDisk

That's a free extra plot, a genuine finding, and it protects you from a reviewer asking "wait, why is your disk read rate zero?"

## Two scheduling notes

**`torch.compile` first-run cost:** 2–6 min of Inductor compilation on first invocation, and 10–25 min with `mode="max-autotune"`. It must be excluded from timing and cached via `TORCHINDUCTOR_CACHE_DIR`. Also — Inductor on native Windows needs Visual Studio Build Tools (`cl.exe`) present. Test this on **Day 1**, not Day 5. If it fights you, that's the one thing that might push the compile experiments into WSL2.

**Total GPU time: ~10–12 hours over 6 days.** That's under 2 hours a day of actual compute, almost all of it batchable overnight. Your real constraint is writing the harness and reading profiler output — which is exactly the practical-coding muscle you're trying to build, so the time lands in the right place.
