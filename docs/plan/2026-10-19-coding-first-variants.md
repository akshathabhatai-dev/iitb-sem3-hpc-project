# Plan — Coding first: all optimisation rungs + named baseline/final variants + evaluation runbook

## Context

The approved study plan ([docs/plan/2026-10-18-project1-training-optimisation.md](docs/plan/2026-10-18-project1-training-optimisation.md)) interleaved coding and measurement step by step. Steps 0 and most of Step 1 are done and committed (`60d4ebf`): harness, machine model, baselines, stall ladder, torch.profiler/HTA. The user now wants to **write all remaining code first** and do the evaluation and profiling later, following a written runbook. They also want **baseline and final kept separate** so either can be profiled on demand, any number of times. The chosen approach (asked and answered) is **named variants on the shared engine only**, plus one profile command. Standalone scripts were considered and rejected: they'd need their own timing (an unfair comparison), they'd lose the ablation rungs, and they'd drift from the configs. The study design itself (rungs, metrics, protocol, expectations map) is unchanged.

Constraints for this phase: **no benchmarking or profiling runs.** The only runs allowed are functional smoke tests — seconds-long, `--force`, results discarded — to prove each variant executes. The CLAUDE.md rules still hold: a new config per rung, no in-place behaviour change to measured rungs, no large traces in git.

## Scope: Project 1 *and* Project 5

Both projects are in scope, as in the study plan. Project 5 (data pipelines) is Project 1's first optimisation axis: §2 is entirely Project 5 work, and §3 is Project 1's compute work.

| Project 5 objective item | Where it is covered |
|---|---|
| Multiprocessing | `r1_workers`: worker sweep to the knee, persistent workers (Windows spawn cost) |
| Prefetching | `r2_pinned_prefetch`: `prefetch_factor`, pinned memory, side-CUDA-stream H2D overlap |
| Parallel I/O | `r4_shards`: WebDataset shards read in parallel by workers; pre-resized files |
| Caching | `r4b_packed` in-memory tier; cold / warm / in-memory storage tiers (RAMMap); cached tokenisation (`b1`) |
| "Identify and eliminate data bottlenecks" | Stall-attribution ladder (S0–S3), loader supply-vs-demand sweep (`tools/mb_loader.py`), py-spy on workers, CPU core-s per image, uint8 transfer + GPU normalise (`r3`), GPU decode (`r5`, stretch), BERT padding waste (`b2`/`b3`) |

**Re-scoping later (Project 1 only, or Project 5 only) is a config/suite change, not a code change.**
- **Overlays**: `hpc/config.py` gains list inheritance, `inherits = ["a.toml", "b.toml"]`, merged left to right (~5 lines). Compute settings also live as overlays (`configs/<model>/overlays/compute_{fp32_naive,bf16_nhwc,compiled}.toml`), so any data rung × any compute level is a 2-line config. The data × compute matrix is built this way.
- **Pointer config**: the compute chain inherits `configs/<model>/loader.toml` ("the input pipeline the compute ladder runs on"), not a specific data rung. In full scope it points at `r4_shards` (ResNet) / `b1_pretokenized` (BERT).
- **Scope suites** (written now; all three run the same code):

| Scope | What runs | Change needed |
|---|---|---|
| P1 + P5 (default) | full data ladder, then compute ladder; matrix; leave-one-out | none |
| P1 only | `r1`/`r2` (an unstarved loader is needed for compute gains to show, and it covers "CPU multithreading") + the compute ladder | point `loader.toml` at `r2_pinned_prefetch` (1 line); run `scope_p1_only` |
| P5 only | data ladder r0→r4(+r5), storage tiers, supply sweep, stall attribution, BERT b1–b3, each on a **fixed fast consumer** (`compute_bf16_nhwc` overlay) so loader gains stay visible | run `scope_p5_only` (configs `p5/*` = data rung + compute overlay) |

- Project 5-only code stays isolated in its own files/functions (`tools/build_shards.py`, `tools/mb_loader.py`, the shard/packed loaders, the cold-cache tier), so under P1-only it sits unused or can be deleted cleanly.

## First actions after approval

1. Save this plan verbatim to `docs/plan/2026-10-19-coding-first-variants.md`.
2. Update `CLAUDE.md`'s "Current plan" pointer to list both the study plan and this one.

## 1. Named variants + one profile command (the user's "separate" request)

- `configs/<model>/baseline.toml` — inherits `base.toml` unchanged; header says *frozen naive baseline, never edit*.
- `configs/<model>/final.toml` — inherits the last rung of each chain (all optimisations). It is provisional until evaluation picks the worker count and compile mode; the runbook covers finalising it.
- **`tools/profile.py`** (new; replaces `tools/profile_{nsys,ncu,pyspy}.ps1`):
  `uv run python -m tools.profile --model resnet50|bert --variant baseline|final|<rung> --tool bench|torch|nsys|ncu|pyspy|all [--repeats N] [--label x] [--kernels regex] [--force]`
  - Each invocation writes to `results/profiles/<variant>/<model>/<tool>/<YYYYmmdd-HHMMSS>[-label]/` plus a `run.json` manifest (command, git SHA, config hash, pre-flight). Repeated profiling never overwrites.
  - `bench` runs `hpc.train --mode bench` N times into `results/raw/variants.csv` (suite `variant:<name>`).
  - `ncu`, when `--kernels` is not given, picks the top-3 kernels from the latest nsys run of the same variant. It recognises the `ERR_NVGPUCTRPERM` error and prints the fix.
  - Reuses `hpc.env.find_tool`/`preflight`/`fingerprint`, and `tools/profile_run.py`, which gains `--out DIR` instead of the tag-derived path.
- **`analysis/compare.py`** (new): `--model resnet50 [--a baseline --b final]` prints a side-by-side table from `variants.csv` plus the latest profile artefacts (HTA idle %, top kernels, data-wait, power limit).

## 2. Data-pipeline rungs (Step 2 code)

**ResNet chain** (each inherits the previous): `r1_workers` (8 workers, persistent; worker count provisional until the sweep) → `r2_pinned_prefetch` (pinned, `prefetch_factor=4`, side-stream prefetcher) → `r3_uint8_gpu` → `r4_shards` (pre-resized 256 px, WebDataset).
Off-chain storage variants: `r4b_packed` (memory-mapped packed bytes, the "in-memory" tier) and `r4c_resized_files` (pre-resized per-file JPEGs; separates "smaller JPEG" from "container format"). Stretch: `r5_nvjpeg` (GPU decode).

- **`tools/build_shards.py`** (new): one parallel pass (multiprocessing) over train and test. It resizes the short side to 256 and re-encodes JPEG q90, writing:
  - `data/food-101-256/images/`;
  - WebDataset tars, ~1000 samples each (train order shuffled once, seeded);
  - `packed/{split}.bin` plus an `_index.npy` of (offset, length, label).

  Build time is logged, as the one-off cost of "doing the work once".
- **`hpc/data/vision.py`**:
  - New `data.root` key.
  - `Food101Packed`: the memmap is opened lazily per worker, which is spawn-safe.
  - A WebDataset pipeline with `split_by_worker` and a shuffle buffer.
  - nvJPEG path: workers read bytes only, then the main process runs `decode_jpeg(list, device="cuda")` followed by per-image v2 crop/flip on the GPU.
- **`tools/mb_loader.py`** (new): loader-only supply sweep — img/s and CPU core-s per image vs `num_workers`, and the epoch-boundary stall with and without persistent workers. Writes `results/raw/loader_supply.csv`.

**BERT**: `b1_pretokenized` (cached Arrow, 2 workers, still pad-128). Off-chain branches from it: `b2_dynamic_pad` (`DataCollatorWithPadding`, `pad_to_multiple_of=8`) and `b3_buckets` (new `LengthBucketSampler`: length-sorted chunks, padded to the smallest of 16/32/64/128, so at most 4 static shapes).
- `hpc/train.py`, shape-aware accounting: per step, record the sequence length and real-token count from the CPU batch, which needs no GPU sync. FLOPs come from a per-length cache (FlopCounter at setup for each bucket or multiple of 8). New metrics: `useful_tokens_per_s` and `padded_token_frac`.
- **`tools/mb_padding.py`** (new): SST-2 length distribution and the padded fraction under pad-128, dynamic padding and buckets (CPU only, seconds).

## 3. Compute rungs (Step 3 code)

**ResNet** continues from `loader.toml` (→ `r4_shards`): `c1_runtime` (cuDNN autotune, no per-step sync) → `c2_tf32` → `c3_bf16` → `c4_channels_last` → `c5_compile` → `c6_fused_opt` → `final`.
Side variants: `c3_fp16` (GradScaler), `c5_compile_max_autotune`, `c5_compile_reduce_overhead`.

**BERT** continues from `loader.toml` (→ `b1_pretokenized`) at fixed pad-128 shapes: `bc1_nosync` → `bc2_tf32` → `bc3_bf16` → `bc4_sdpa` → `bc5_compile` → `bc6_fused` → `final` (= `bc6` + bucket settings).

`hpc/train.py` changes:
- Compile-mode plumbing.
- `torch.compiler.cudagraph_mark_step_begin()` each step for the CUDA-graph modes.
- A larger dynamo cache for bucket shapes.
- Recompile count recorded in the result row.

## 4. Final-campaign tooling (Step 4 code)

- Leave-one-out configs: `configs/<model>/lo_no_{bf16,channels_last,compile,loader}.toml` (and the BERT equivalents, including `lo_no_buckets`).
- Matrix configs: `configs/resnet50/matrix/{naive,tuned,full}_{fp32,bf16nhwc,compiled}.toml`, each a 2-line overlay config (data rung + compute overlay).
- Suites: `step2_data`, `step3_compute`, `final_tierA` (5 repeats: baseline, headline rungs, final), `final_tierB` (3 repeats: fine rungs, leave-one-out, matrix, side variants), plus the scope suites `scope_p1_only` and `scope_p5_only`.
- `hpc.train --mode converge` gains `--max-steps` and `--eval-limit` (for smoke tests only).
- `analysis/ncu.py` (ncu CSV → per-kernel arithmetic intensity and TFLOPS for the roofline). `analysis/plots.py` gains figure functions for:
  - the speedup waterfall;
  - supply vs demand;
  - stall attribution before/after;
  - the data × compute matrix;
  - the roofline with kernel points;
  - time-to-accuracy;
  - max batch;
  - padding waste;
  - CPU thread scaling;
  - per-config variance.

  These are written now and checked visually once data exists.

## 5. Correctness checks and smoke gate (the only runs in this phase)

- **`tools/check_pipelines.py`** (new, seconds):
  - GPU vs CPU normalise on the same uint8 batch: max-abs-diff < 1e-3;
  - identical per-class label counts across files / shards / packed;
  - sample-grid PNGs per loader → `results/figures/checks/`;
  - nvJPEG vs PIL on 200 real images (mean/max diff and PSNR, which decides whether D5 is valid);
  - BERT: dynamic/bucket batches carry the same unpadded token ids as pad-128.
- **`tools/smoke_configs.py`** (new): every config runs a few steps with `--force` into suite `smoke` (outputs deleted). It asserts exit 0 and sane rows, then runs a converge smoke (`--max-steps 20 --eval-limit 256`) for baseline and final. About 30–40 min in total, mostly first-time compiles.

## 6. The runbook — `docs/RUNBOOK.md` (written last)

A step-by-step guide to evaluation and profiling after coding. Each item has its exact command, duration, outputs, and "done when". Sections:
1. Pre-flight checklist: AC, Best performance, GPU counters, sysmem fallback, RAMMap path, `--record-reference`.
2. Finish the baseline (the rest of `results/notes/step1_progress.md`): nsys, targeted ncu, py-spy, CPU threads, padding stats, convergence references, cold-cache S3, figures, notes → tag `v0-baseline`.
3. Calibrate: loader sweep → set `r1_workers`; compile-mode comparison → finalise `final.toml`.
4. Evaluate Step 2 and Step 3 (suites + quick re-profiles), with tags `v1-data`, `v2-precision`, `v3-layout`, `v4-compile`.
5. Final campaign (tier A/B overnight), "after" profiling, final convergence (2 seeds), figures, notes → tag `v5-final`.
6. **Profile any variant on demand**, with examples of `tools.profile` and `analysis.compare`; and **switching scope** (P1-only / P5-only), with the exact suite and the one-line `loader.toml` change.
7. Time budget per item, and troubleshooting:
   - ncu permissions;
   - nsys not following the venv launcher's child process (falls back to the base interpreter);
   - clearing the compile cache;
   - OOM;
   - pre-flight failures.

`results/notes/step1_progress.md` gets a pointer to the runbook.

## Critical files

New:
- `tools/profile.py`, `tools/build_shards.py`, `tools/mb_loader.py`, `tools/mb_padding.py`, `tools/check_pipelines.py`, `tools/smoke_configs.py`
- `analysis/compare.py`, `analysis/ncu.py`
- `docs/RUNBOOK.md`
- About 35 small TOML configs, and 4 suites

Modified:
- `hpc/config.py` (list inheritance / overlays), `hpc/data/vision.py`, `hpc/data/text.py`, `hpc/train.py`
- `tools/profile_run.py`, `analysis/plots.py`, `CLAUDE.md`

Removed:
- `tools/profile_{nsys,ncu,pyspy}.ps1` (folded into `tools/profile.py`)

`tools/cold_cache_run.ps1` stays, because it needs admin.

Reused as-is: `hpc.env` (`preflight`, `fingerprint`, `find_tool`), `hpc.telemetry.Telemetry`, `hpc.timing.StepTimer`/`nvtx`, `hpc.data.Replay`, `hpc.config.load`, `hpc.results.append_rows`, `tools.warm_cache.warm`, `hpc.bench` (suite runner).

Commits are made in logical chunks (variants+profiler, data rungs, compute rungs, campaign tooling, runbook). No tags: tags mark *measured* milestones and are applied from the runbook.

## Verification

- `tools/check_pipelines.py` passes every assertion; sample grids look right by eye.
- `tools/smoke_configs.py` passes for every config file, including `baseline`/`final` for both models and the converge smoke.
- `tools/profile.py` is exercised once per tool on `baseline` with a tiny window. This proves the nsys child-process capture, ncu auto kernel selection and output-folder layout work, and the outputs are then deleted.
- `analysis.compare` renders a table from the smoke rows (deleted afterwards).
- `hpc.bench --suite <each> --dry-run` lists the expected runs for every suite, including both scope suites.
- Overlay merge check: a matrix config resolves to exactly the data keys of its data rung plus the compute keys of its overlay (asserted in `tools/smoke_configs.py`).

## Amendment (2026-10-19, approved by the user): lean config set

Profiling with nsys / ncu / torch.profiler / py-spy is done for **baseline and final only** (2 per model). Benchmark suites cover the ablation rungs. The config set is trimmed to what the report needs:
- **Kept:** `baseline`/`final` per model, one file per ladder rung (ResNet r1–r4, c1–c6; BERT b1–b3, bc1–bc6), `loader.toml` pointers, and 3 ResNet compute overlays.
- **Dropped:** side variants (FP16, extra compile modes), storage tiers `r4b_packed`/`r4c_resized_files`, the nvJPEG stretch rung (including its code paths and the packed data), leave-one-out configs, and the P5-only scope files and suites.
- **Data × compute matrix:** kept as inline compositions (`"a.toml + b.toml"`, supported by `hpc.config.load`) in `configs/suites/final_matrix.toml`, so it needs no files of its own.
- **Suites:** `step2_data`, `step3_compute`, `final` (5 repeats, ~2.2 h) and `final_matrix` (3 repeats, ~1 h).
- **Re-scoping** to Project 1 only remains a one-line change in `configs/resnet50/loader.toml`. A Project 5-only scope would be built later from the same rungs plus a compute overlay, if ever needed.
