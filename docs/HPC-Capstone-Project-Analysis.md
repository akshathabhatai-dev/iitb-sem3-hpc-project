# HPC for AI/ML — Capstone Project Selection Analysis

*IIT Bombay ePGD · Applied High Performance Computing for AI/ML*
*Constraints: 2 participants · 6 full days max · no C/C++ · single 8 GB laptop GPU*

---

I've gone through all 13 lecture transcripts and checked what your hardware can actually sustain. Here's the analysis.

---

# Bottom line first

| Rank | Project | Complexity /10 | Runs on your PC? | Why this rank |
|---|---|---|---|---|
| **1** | **#1 Training Optimisation** | 5 | ✅ Fully | Best marks-per-risk. Touches Lec 2,3,5,7,12. Zero setup risk. Absorbs #5 legitimately. |
| **2** | **#6 Memory-Efficient Training** | 6.5 | ✅ Mostly (FSDP needs 2 GPUs) | Most intellectually distinctive. Directly answers the prof's own Lec-1 "112 GB for 7B" calculation. Fewest teams will pick it. |
| **3** | **#2 LLM Inference & Serving** | 7.5 | ✅ (needs WSL2) | Highest ceiling. 8 GB is a *feature* here, not a handicap. But your TA Mandar Gurav does vLLM/KV-cache professionally — expert grader cuts both ways. |
| **4** | **#5 Data Pipeline Optimisation** | 4 | ✅ Perfectly | Safest 3–5× speedup in the course. But ceiling is low as a standalone — better as a component of #1. |
| **5** | **#4 Distributed MPI + PyTorch** | 8.5 | ❌ Needs ≥2 GPUs | Best theory fit (Lec 14/15 collectives) but hardware-hostile. 2 GPUs = a 2-point "scaling curve", which is weak. |
| **6** | **#8 Enterprise AI Perf Engineering** | 6 | ✅ | Lowest HPC density per unit effort. Plays to skills you already have as a full-stack engineer, not to the course. Also overlaps your Swasth capstone. |

**My recommendation: Project 1, scoped to include Project 5's data-loader work as "Optimisation #1."** The professor states the correct method explicitly in Lec 5 — *fix the data path before you touch the math* — so this isn't padding, it's the right sequence. That gives you four optimisation axes (loader → precision → memory layout → kernel fusion) and a guaranteed headline number.

---

# Your hardware, honestly

**Core Ultra 9 185H** (16C/22T), **64 GB DDR5-5600**, **RTX 3000 Ada Laptop 8 GB** (AD106, CC **8.9**, 4608 CUDA cores, ~192 GB/s, 4th-gen Tensor Cores **with FP8**), ~286 GB free, Windows 11.

Three facts drive every decision below:

1. **8 GB VRAM is the binding constraint.** Full fine-tuning caps out around 350–400 M params. Anything beyond that needs LoRA/QLoRA or quantisation.
2. **CC 8.9 means you have FP8** — T4s on Kaggle/Colab do not, and neither do most classmates' cards. Free differentiator.
3. **It's a laptop.** The GPU will thermally throttle mid-benchmark. The professor's Lec-5 line is *"do not guess, scientifically measure."* Most teams will report a single timing run. **Log `clocks.sm`, `power.draw` and `temperature.gpu` alongside every benchmark** and report variance. This one methodological detail will separate you from the field — and it's free.

---

# Shared machinery (all projects)

Build this once, Day 1. It's how you satisfy expectations 4 and 5 everywhere.

**`bench.py`** — warmup iterations discarded, ≥5 repeats, report median + p5/p95 (never mean-of-one), `torch.cuda.synchronize()` bracketing every timed region, fixed seeds, Windows power plan pinned to *Best Performance*, and a background thread logging:

```
nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv -lms 200
```

Everything lands in a CSV → matplotlib → plots. Same harness, every experiment, every project.

**Repro kit:** git repo with one tagged commit per optimisation step (`v0-baseline`, `v1-loader`, `v2-amp`…), `requirements.txt` + `pip freeze`, a Dockerfile, and driver/CUDA/cuDNN versions printed into the report. Lec 1 called out reproducibility and version control as a course theme — spend 30 minutes on it and it's free marks.

**NVTX markers.** In Lec 12, Mandar spends several minutes on how PyTorch's own step markers make an `nsys` timeline readable. Wrap your phases (`load`, `h2d`, `fwd`, `bwd`, `opt`) in `torch.cuda.nvtx.range_push/pop`. Your timeline screenshots become self-explanatory in the presentation.

---

# Project 1 — Performance Optimisation of DL Training

**Rank 1 · Complexity 5/10 · 1 GPU · Runs entirely on your laptop**

### What to do, exactly

Train two workloads with deliberately different arithmetic intensity — ResNet-50 (convolution-dominated) and BERT-base (GEMM-dominated) — starting from a naive FP32 baseline with a single-worker DataLoader. Profile to establish that the baseline is input-bound, not compute-bound. Then apply four optimisations in order and measure each independently: (1) data-loader parallelism + pinned memory + prefetch, (2) AMP with BF16 and TF32, (3) `channels_last` memory format for the CNN, (4) `torch.compile` kernel fusion. Finish by answering the professor's own Lec-3 question with measured data: *why does FP32→BF16 give ~1.8× and not 2×?*

### Stack

PyTorch 2.x (native Windows, no WSL needed), `torch.amp`, `torch.compile` (Inductor), `timm`, HF `transformers` + `datasets`, PyTorch Profiler + TensorBoard, Nsight Systems, Nsight Compute, NVTX.

### Exact models & data

- `timm/resnet50.a1_in1k` → fine-tune on **Imagenette** (`frgfm/imagenette`) or **Food-101** (`ethz/food101`). bs=96 @224px under AMP ≈ 6–7 GB. ✅
- `bert-base-uncased` → SST-2 from `nyu-mll/glue`. bs=32, seq=128 ≈ 3–4 GB. ✅
- Optional third: `google/vit-base-patch16-224` to show a transformer *on images* — isolates architecture from modality.

### GPUs / where to run

**1 GPU. Your machine is sufficient for 100% of this project.** No cloud needed at all. That's the main reason it ranks first.

### How to profile

1. `torch.profiler` with `ProfilerActivity.CPU/CUDA`, `record_shapes=True`, `profile_memory=True` → TensorBoard trace. Read off the **DataLoader share of step time** (Lec 5: >50% confirms I/O-bound).
2. `nsys profile -t cuda,nvtx,osrt -o baseline python train.py` → timeline. Look for gaps between kernels = GPU starvation.
3. `ncu --set full --kernel-name regex:... ` on the top-3 kernels → check **Tensor Core utilisation**, achieved occupancy, memory throughput. This is where you prove BF16 actually hit the tensor cores rather than just halving bytes.
4. `ncu --set roofline` → place each kernel on the roofline. Lec 7 gives you the classification scheme: element-wise ops = low arithmetic intensity (memory-bound), GEMM = high AI (compute-bound).

### Grounding in lectures

- **Lec 3**: tensor cores do matrix-multiply-accumulate in one instruction at reduced precision; dimensions should be multiples of 8. Also NCHW vs **NHWC** — that's exactly `channels_last`, and it's a measurable win the prof explicitly flagged.
- **Lec 3**: *"you could get 1.8× speedup… but you could not get 2× — why?"* Your project's headline finding. Answer with `ncu` data: FP32 master-weight copies, loss-scaling overhead, and the layers that never leave FP32 under autocast.
- **Lec 5**: GPU util fluctuating 30–60% at 800 ms/step = data starvation, not a compute limit.
- **Lec 7**: element-wise ops have low AI → fuse them. That's `torch.compile`'s whole job.
- **Lec 12**: NVTX step markers; pick the profiler that answers the question you're asking.

### Meeting the 5 expectations

1. **Working baseline** — FP32, `num_workers=0`, NCHW, eager mode. Record accuracy curves so you can prove later that optimisations didn't break convergence (a reviewer *will* ask).
2. **Identify bottlenecks** — Profiler evidence in three layers: PyTorch Profiler says "DataLoader = 58% of step"; `nsys` timeline shows the literal gaps; `ncu` shows top kernels at 0% tensor-core utilisation. Three independent tools agreeing is a very strong report section.
3. **Two+ optimisations** — You have four. Apply them **one at a time** and keep the ablation table. A combined 4-at-once number is worth far less than four isolated deltas.
4. **Quantify** — Table: throughput (img/s, tok/s), step time (median + p5/p95), peak VRAM, achieved TFLOPS vs the card's BF16 peak, GPU utilisation, and %-of-roofline. Plots: stacked step-time breakdown per config; speedup waterfall; roofline scatter before/after.
5. **Report** — 10–12 pages. Include the **negative result** (whichever optimisation underperformed and why). Negative results with a correct explanation read as real engineering; everything-worked reads as a tutorial.

---

# Project 6 — Memory-Efficient Training of Large Neural Networks

**Rank 2 · Complexity 6.5/10 · 1 GPU (FSDP part needs 2)**

### What to do, exactly

Build a *memory budget model* from first principles, then test it. Start with `Qwen/Qwen2.5-0.5B` under naive FP32 Adam, which will OOM on 8 GB — predict that it will, from the professor's 16-bytes-per-parameter arithmetic, then show the OOM. Then add techniques in a ladder — AMP, 8-bit Adam, gradient checkpointing, gradient accumulation, LoRA, QLoRA — and after each, record (a) measured peak VRAM vs predicted, (b) the largest batch size that now fits, (c) the throughput cost. End with FSDP/ZeRO-3 across 2× T4 on Kaggle to show sharding beyond a single device. Deliverable: a "largest trainable model vs. technique" curve for an 8 GB card.

### Stack

PyTorch, HF `transformers` + `peft` + `accelerate`, `bitsandbytes` (8-bit Adam, NF4), `torch.utils.checkpoint`, FSDP or DeepSpeed ZeRO, and critically `torch.cuda.memory._record_memory_history()` + `_dump_snapshot()` → the **memory timeline visualiser** at pytorch.org/memory_viz.

### Exact models & data

- Full FT ladder: `Qwen/Qwen2.5-0.5B` (OOMs naive — that's the point) and `HuggingFaceTB/SmolLM2-360M` (just fits, so each technique visibly buys batch size).
- LoRA tier: `Qwen/Qwen2.5-1.5B`.
- QLoRA tier: `Qwen/Qwen2.5-3B` and stretch to `Qwen/Qwen2.5-7B` (NF4 base ≈ 3.8 GB — **training a 7B on a laptop is your presentation headline**).
- Data: `wikitext-2-raw-v1` or `tatsu-lab/alpaca` — small, fast, non-distracting.

### GPUs / where to run

**1 GPU for everything except FSDP sharding.** For that: **Kaggle Notebooks, accelerator = "GPU T4 × 2"** — free, 2× T4, roughly 30 GPU-hours per week, 12-hour sessions. Note T4 is Turing: **no BF16, no FP8** — use FP16 with loss scaling there and say so in the report.

### How to profile

- **The money shot:** `torch.cuda.memory._record_memory_history(max_entries=100000)` → snapshot → the memory-viz timeline. You get a colour-coded picture of parameters vs gradients vs optimiser state vs activations over one training step, for each config. Six of these side by side is an outstanding slide and nobody else will have it.
- `torch.cuda.max_memory_allocated()` / `memory_summary()` for hard numbers.
- `nsys` to measure the **recompute cost** of gradient checkpointing — you'll literally see forward kernels replayed during backward.
- `nvidia-smi --query-gpu=memory.used -lms 100` for the allocator-vs-driver gap (fragmentation).

### Grounding in lectures

This project *is* Lecture 1, slides 414–422. The professor walks through it by hand: BF16 weights 2 B + gradients 2 B + FP32 master weights 4 B + Adam moments 8 B = **16 bytes per parameter**, therefore 7 B params = **112 GB before a single activation**, therefore an 80 GB H100 *cannot hold it* — *"forget being slow, it's impossible."* Lec 5 adds checkpointing as the standard OOM response and ties it to fault tolerance on long runs.

A beautiful finding to lead with: **AMP alone does not reduce optimiser-state memory at all** (still 16 B/param — it only cuts activations). Most people assume mixed precision halves everything. Measuring and explaining this is exactly the kind of thing that gets remembered in a viva.

### Meeting the 5 expectations

1. **Baseline** — FP32 + Adam on the 0.5B model, documented OOM, with a predicted-vs-actual memory table at the point of failure.
2. **Bottlenecks** — Here the "bottleneck" is capacity, not time. Memory snapshots attribute every byte to a category; identify which category dominates at each model scale (activations dominate at small scale, optimiser state at large scale — show the crossover).
3. **Two+ optimisations** — Six available. Report both axes for each: memory saved **and** throughput cost. Gradient checkpointing ≈ 40% activation memory for ≈ 25–30% throughput — that quantified trade-off is the project's spine.
4. **Quantify** — Table of predicted vs measured bytes/param across configs (validates the Lec-1 model). Plot: max trainable params vs technique. Plot: tokens/s vs peak VRAM Pareto frontier. Plot: max batch size per config.
5. **Report** — Lead with the analytical memory model, then the empirical validation, then the Pareto frontier. Close with "what would it take to train 7B properly" using *their* numbers. This structure — predict, measure, reconcile — reads as science rather than tinkering.

---

# Project 2 — High-Performance LLM Inference and Serving

**Rank 3 · Complexity 7.5/10 · 1 GPU · Needs WSL2**

### What to do, exactly

Establish a naive baseline — HF `transformers` `.generate()`, batch size 1, no KV-cache optimisation — and measure TTFT, inter-token latency and throughput under a realistic request trace. Move to vLLM and measure the gain from PagedAttention + continuous batching alone. Then layer on AWQ 4-bit weights, FP8 KV cache (your Ada card supports it; T4s don't), and prefix caching. Sweep concurrency from 1 to 64 to find the latency/throughput knee. Finish by serving a 7B model on an 8 GB laptop GPU — the practical edge-deployment story.

### Stack

**WSL2 Ubuntu** (vLLM has no native Windows build), vLLM + its `benchmark_serving.py` and Prometheus metrics endpoint, HF `transformers` baseline, AutoAWQ, `nsys`, `ncu`, PyTorch Profiler.

### Exact models

- Baseline: `Qwen/Qwen2.5-1.5B-Instruct` (BF16 ≈ 3.1 GB, leaves ~4 GB of KV cache)
- Quantised: `Qwen/Qwen2.5-1.5B-Instruct-AWQ`
- Headline: `Qwen/Qwen2.5-7B-Instruct-AWQ` with `--max-model-len 2048 --gpu-memory-utilization 0.92 --kv-cache-dtype fp8`
- Safe middle tier if 7B is too tight: `Qwen/Qwen2.5-3B-Instruct-AWQ`
- Workload: ShareGPT trace (vLLM ships the loader) for realistic variable-length prompts.

### GPUs / where to run

**1 GPU is genuinely correct here** — single-GPU serving is the real deployment scenario, so 8 GB is not a compromise. No cloud needed.

### How to profile

This is where the lecture material is densest. Mandar lays out the exact three-layer stack in Lec 10 and 13:

1. **vLLM's own instrumentation** — per-request TTFT, TPOT, prefill vs decode split, queue time, KV-cache hit rate, via its logs and `/metrics`.
2. **PyTorch Profiler** — per-batch operator breakdown.
3. **Nsight** — per-kernel times and H2D/D2H transfer volume.

He also flags the key limitation directly: *the profiler has no idea which request a kernel belongs to once you batch* — so you must bridge request-level and hardware-level metrics by judgment. **Say this explicitly in your report.** Showing you understand that boundary is worth more than any single number.

**Platform caveat:** Nsight Compute on WSL2 works on **Windows 11** with driver ≥525 and a recent NCU build — profiling under WSL requires WSL 2, and is supported on Windows 11 WSL with NVIDIA display driver 525 or higher. You're on Win 11, so you're fine, but you must enable *"Allow access to GPU performance counters to all users"* in the NVIDIA Control Panel first. Nsight Systems' GPU-metrics sampling is still flaky under WSL — budget for falling back to kernel-trace only.

### Grounding in lectures

Lec 10 and Lec 13 are substantially this project. Mandar introduces himself as a principal engineer working on **KV cache and the vLLM stack**, and explains per-token KV cache sizes (56–120 KB/token) and why context length is the limiting resource in modern inference.

**Weigh this carefully both ways.** He will grade this with real professional expertise — a strong submission will land exceptionally well, and a shallow one will be transparent to him in seconds. He also offered Saturday office hours specifically for project profiling questions. If you pick this, use them in week one.

### Meeting the 5 expectations

1. **Baseline** — HF `.generate()`, bs=1. Report TTFT, TPOT, end-to-end latency, tokens/s, VRAM. Measure the degenerate case too (static batching with padding) so continuous batching's gain is visible.
2. **Bottlenecks** — Prove prefill is **compute-bound** and decode is **memory-bandwidth-bound** (the central fact of LLM inference). Evidence: `ncu` showing decode kernels at near-peak DRAM throughput but low FLOPS; plot achieved bandwidth vs your card's ~192 GB/s. This single plot demonstrates roofline thinking from Lec 7 better than anything else in the course.
3. **Two+ optimisations** — Four available: continuous batching, AWQ, FP8 KV cache, prefix caching. Isolate each.
4. **Quantify** — Latency/throughput Pareto curve across concurrency 1→64. TTFT p50/p95/p99 per config. Tokens/s per GB of VRAM. Quality check: perplexity or a small eval before/after quantisation — **do not skip this**, or "4× faster" means nothing.
5. **Report** — Lead with the prefill/decode roofline split. Then the optimisation ladder. Then the serving-capacity conclusion: *"this laptop GPU sustains N concurrent users at p95 < 500 ms."* That framing matches what the prof described in Lec 1 as dynamic inference load scaling with users.

---

# Project 5 — Optimisation of Data Pipelines for AI/ML Workloads

**Rank 4 · Complexity 4/10 · 1 GPU · Perfect hardware fit**

### What to do, exactly

Take a GPU-bound-capable training job and deliberately starve it with a naive loader — per-item JPEG decode, `num_workers=0`, no pinned memory, synchronous H2D copies. Profile to prove the GPU idles 40–70% of each step. Then rebuild the input path in stages: multiprocess workers with persistent workers and prefetch, pinned memory with `non_blocking=True` transfers on a separate CUDA stream, sequential-read sharding via WebDataset tar shards instead of random small-file reads, and finally NVIDIA DALI to move JPEG decode onto the GPU's hardware decoder. Measure the storage tier's contribution by comparing NVMe vs a RAM-disk.

### Stack

PyTorch DataLoader (`num_workers`, `pin_memory`, `prefetch_factor`, `persistent_workers`), **NVIDIA DALI**, **WebDataset**, Pillow-SIMD, CUDA streams, PyTorch Profiler, `py-spy` (CPU-side worker flamegraphs), Windows Resource Monitor or `iostat` under WSL for disk throughput.

### Exact models & data

- `timm/resnet50.a1_in1k` — the model is almost incidental; it is the *consumer*. ResNet-50 is ideal because it's fast enough to out-eat a bad loader.
- **Food-101** (`ethz/food101`, 101 k JPEGs, ~5 GB) — large enough that the loader genuinely hurts. Imagenette is a fallback if disk space is tight.
- Optional second modality: `openai/whisper-small` on an audio set, where decode cost per sample is much higher — shows the effect generalises.

### GPUs / where to run

**1 GPU. Your 16-core/22-thread CPU + NVMe is the ideal rig for this** — you have enough CPU headroom to actually show the worker-count sweep saturating.

### How to profile

- PyTorch Profiler → DataLoader-vs-compute share of step time. This is the single headline metric.
- `nsys` timeline → the gaps between kernels are literally the starvation, visually.
- `nvidia-smi dmon` → watch utilisation oscillate 30–60% in the baseline and flatten to 90%+ after.
- `py-spy dump --pid <worker>` → where worker processes actually spend time (usually JPEG decode).
- Disk counters → prove whether you're storage-bound or CPU-decode-bound. These need different fixes; conflating them is the classic mistake.

### Grounding in lectures

**Lec 5 contains a live demo of exactly this project.** The professor profiles a run where loading dominates compute (0.347 s compute vs a much larger loader time), applies prefetch/overlap, and gets **1.5×**. He then walks a diagnostic: GPU util oscillating 30–60%, step time 800 ms, DataLoader at 55% → *"this is data starvation, not the compute limit"* → add loaders → step time drops to 380 ms. And he gives the engineering principle: **don't optimise the math first** — you risk introducing bugs in code you already trust, and it's usually not the fastest fix anyway.

Lec 2 provides the theory (memory hierarchy, prefetchers, the data-movement bottleneck), Lec 4 provides the vocabulary (task decomposition: loading overlapped with computing).

### Meeting the 5 expectations

1. **Baseline** — The naive loader. Document it honestly as deliberately naive; don't pretend it's a strawman you found.
2. **Bottlenecks** — You must distinguish **three** possible causes: disk throughput, CPU decode, or H2D transfer. Profile each separately and name which one you actually had. Most teams will find one and assume it's the only one.
3. **Two+ optimisations** — Four available. Sweep `num_workers` from 0 to 22 and find where it saturates — that curve is an Amdahl's-law demonstration in miniature.
4. **Quantify** — Samples/s, step time, GPU utilisation, CPU utilisation, disk read MB/s, per config. Plot: throughput vs `num_workers` (shows the knee). Plot: stacked step-time breakdown. Plot: NVMe vs RAM-disk.
5. **Report** — The risk with this project is *looking easy*. Counter it by adding a roofline/arithmetic-intensity section (Lec 7) proving where the ceiling now is, and by computing the theoretical maximum your storage and CPU can feed — then showing how close you got.

**Honest caveat:** as a standalone 6-day project for two people, this is thin. It is excellent as the first third of Project 1.

---

# Project 4 — Distributed Deep Learning Using MPI and PyTorch

**Rank 5 · Complexity 8.5/10 · Needs ≥2 GPUs · Does NOT run on your PC**

### What to do, exactly

Build a data-parallel training job with `torch.distributed` DDP over NCCL, and measure strong and weak scaling separately. Write a standalone collective microbenchmark that times all-reduce across message sizes from 1 KB to 1 GB and fit the α + β·n cost model to extract real latency and bandwidth for your interconnect. Train two models with deliberately different compute-to-communication ratios — a small one that scales badly and a larger one that scales well — and explain the difference from the measured ratio. Then apply gradient bucketing, gradient accumulation with `no_sync()`, and communication/computation overlap, and show each closing part of the efficiency gap.

### Stack

`torch.distributed` (DDP, NCCL backend), `torchrun`, `mpi4py` for the explicit-MPI collectives portion, Gloo backend for CPU-rank experiments, `nsys` with multi-rank capture, `nccl-tests`.

### Exact models & data

- Low compute/comms ratio (scales badly): `distilbert-base-uncased` on SST-2 — 66 M params means a 264 MB all-reduce every step against a short compute step.
- High ratio (scales well): `timm/resnet50.a1_in1k` on Imagenette.
- **Running both is the whole point** — it's the empirical demonstration of Lec 15's *"I skew my ratio of communication to compute."*

### GPUs / where to run

**Minimum 2 GPUs. Your laptop cannot do this.** Options, in order:

1. **Kaggle, "GPU T4 × 2"** — free, 2× T4 with roughly 30 GPU-hours/week. Primary option. But 2 GPUs gives you only a 2-point scaling curve, which is genuinely weak evidence.
2. **CPU ranks via Gloo on your laptop** — 1/2/4/8/16 ranks on the Ultra 9. Slow in absolute terms, but it gives you a *real five-point scaling curve* and a clean Amdahl fit. Strongly recommended as a supplement, not a replacement.
3. **Vast.ai / RunPod** — 2–4× RTX 4090 at roughly $0.4–0.8/GPU-hr. Ten hours ≈ ₹500–900. Worth it if you commit to this project.
4. **Ask the department.** In Lec 1 the professor said directly: *"If you need any specific hardware for your project, we can discuss what the requirements are."* That is an open offer. Nobody will take it. Take it.

### How to profile

- `nsys profile` per rank, then open all reports together and align timelines → you literally see ranks waiting at the all-reduce barrier.
- Custom all-reduce microbenchmark → fit α + β·n → report measured latency and effective bandwidth.
- `NCCL_DEBUG=INFO` → confirm which transport was selected (NVLink vs PCIe vs shared memory — matters enormously).
- PyTorch Profiler's distributed view → per-step communication vs computation split.

### Grounding in lectures

Lectures 14 and 15 are almost entirely this project. The message cost model **α + β·n**, why many small messages are latency-dominated and few large ones bandwidth-dominated, why gradients get **bucketed** into one large all-reduce, ring all-reduce being ≈2n and independent of P while all-to-all is O(P·n), collectives being blocking by nature, and the scaling limit where communication starts dominating computation. Lec 4 has the 8-GPU efficiency example (5.5/8) and asks you to find the serial part. Lec 4 also defines strong vs weak scaling and insists: *"when you say you scaled to 256 GPUs, you must show which one you did."*

**Intellectually this is the best-matched project in the list.** It fails only on hardware.

### Meeting the 5 expectations

1. **Baseline** — Single-GPU training, carefully timed. For distributed work the baseline must also include a correctness check that N-GPU training converges equivalently to 1-GPU at matched global batch size.
2. **Bottlenecks** — The all-reduce. Quantify it two ways: the microbenchmark's α and β, and the measured per-step communication fraction. Reconcile them.
3. **Two+ optimisations** — Bucket size tuning, `no_sync()` gradient accumulation, overlap, and gradient compression (FP16 all-reduce) if time allows.
4. **Quantify** — Speedup and parallel efficiency vs rank count, **for both strong and weak scaling, plotted separately**. Communication fraction vs rank count. Measured α/β vs the theoretical interconnect spec.
5. **Report** — Your strongest possible section is an honest *"we only had 2 GPUs, so here is what we measured and here is what the α+β·n model predicts at 8 and 64 ranks."* Extrapolating from a validated model is a legitimate HPC result and turns the hardware limitation into a deliberate methodological choice.

---

# Project 8 — Performance Engineering of an Enterprise AI Application

**Rank 6 · Complexity 6/10 · 1 GPU · Runs on your PC**

### What to do, exactly

Build or take a realistic AI service — a RAG endpoint with embedding, vector retrieval and LLM generation behind FastAPI. Load-test it to find where it breaks. Profile across the whole stack to attribute latency to each tier: HTTP handling, tokenisation, embedding, vector search, LLM generation, and serialisation. Then optimise: dynamic request batching at the server, embedding caching, ONNX Runtime or TensorRT for the embedding model, and async I/O for the retrieval step. Report p50/p95/p99 latency and sustained RPS before and after, under varying concurrency.

### Stack

FastAPI + `uvicorn`, `sentence-transformers`, FAISS or Chroma, vLLM or `transformers`, **Locust** or **k6** for load generation, `py-spy` flamegraphs, ONNX Runtime / TensorRT, Prometheus + Grafana.

### Exact models

- Embedding: `sentence-transformers/all-MiniLM-L6-v2` (22 M, ONNX-exports cleanly, great before/after story)
- Generation: `Qwen/Qwen2.5-1.5B-Instruct`
- Reranker (optional): `cross-encoder/ms-marco-MiniLM-L-6-v2`

### GPUs / where to run

1 GPU. Fits comfortably.

### How to profile

`py-spy record` → flamegraph of the serving process. Locust → latency percentiles under load. `nsys` for the GPU segments. Prometheus → time-series of queue depth and GPU utilisation. OpenTelemetry spans per tier for end-to-end attribution.

### Grounding in lectures

Thinner than the others. Lec 1 mentions dynamic inference load scaling with user count, and Lec 10's profiling-layer hierarchy applies. But the HPC *content* — precision, memory hierarchy, collectives, roofline, arithmetic intensity — barely appears. A student in Lec 10 asked specifically about profiling across distributed services with database dependencies, and the answer was essentially "that's a different and harder problem" — which is a fair description of why this project drifts from the course.

### Meeting the 5 expectations

1. **Baseline** — Synchronous, one-request-at-a-time service. Honest p50/p95/p99 under a fixed trace.
2. **Bottlenecks** — This is actually the hardest expectation here, because the bottleneck is usually Python-side or queuing rather than GPU. You'll need `py-spy` and queue-depth telemetry more than Nsight. Defensible, but it's not what the course taught.
3. **Two+ optimisations** — Dynamic batching, ONNX/TensorRT, caching, async I/O. All fine.
4. **Quantify** — Latency percentiles vs concurrency, sustained RPS, cost-per-1000-requests, GPU utilisation.
5. **Report** — To make this score well in an *HPC* course you must force a hardware-level section in: a roofline for the embedding model, an arithmetic-intensity analysis of the generation step. Which is doing Project 1 or 2's work anyway, inside a harder wrapper.

**Why it's last:** it's the easiest project for you personally, and that's precisely the problem. You're a full-stack engineer — building a profiled FastAPI service demonstrates skills you already had before this course. It also overlaps your Swasth capstone, and the professor explicitly separated the two in Lec 1. Low HPC density per day of work.

---

# Concrete 6-day plan (for the recommended Project 1 + 5)

| Day | Person A | Person B |
|---|---|---|
| 1 | Baseline ResNet-50 train loop, naive loader, correctness + convergence reference | `bench.py` harness, NVTX instrumentation, thermal/clock logging, git + repro kit |
| 2 | Full profiling sweep: PyTorch Profiler, nsys, ncu. Establish I/O-bound. | Baseline BERT-base run + profile. Build the plotting pipeline. |
| 3 | Data-pipeline ladder: workers → pinned → prefetch → WebDataset shards | DALI GPU decode path; storage-tier comparison (NVMe vs RAM-disk) |
| 4 | AMP/BF16 + TF32; `ncu` tensor-core verification; chase the 1.8×-not-2× question | `channels_last`; measure the NHWC win; verify convergence unchanged |
| 5 | `torch.compile` fusion; roofline placement of all kernels before/after | Full ablation re-run, 5 repeats each, final plots |
| 6 | Report writing | Presentation + rehearsal |

Keep Day 6 clear. The professor said in Lec 1 there will be **strict templates** for the report, the work-division document, and the presentation, and that even for group projects **evaluation is individual** — so both of you need to be able to defend every number.

---

Two things worth doing this week regardless of which you pick:

- **Book TA time with Mandar Gurav.** He offered Saturday sessions specifically for project profiling queries in Lec 13. Fifteen minutes with a working inference engineer will save you a day.
- **Ask about hardware.** The offer in Lec 1 was explicit and conditional on you asking. If you get 4–8 GPUs, Project 4 jumps from rank 5 to rank 1 instantly.
