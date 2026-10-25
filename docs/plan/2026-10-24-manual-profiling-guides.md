# Plan — Manual profiling with Nsight / RAMMap, one GUIDE per model; suites only for timing

## Context

Decision (user): suites (`hpc.bench --suite …`) are used **only for timing**, meaning repeated runs of every
`stage*.toml`. Profiling becomes **manual**: per stage, a copy-paste capture command from the guide, then
the Nsight Systems / Nsight Compute GUI for screenshots and exported numbers. RAMMap is used for the cold-cache runs.
There are two self-contained guides: `docs/GUIDE_resnet50.md` and `docs/GUIDE_bert.md`. **Any Python code whose output
Nsight Systems / Nsight Compute (or RAMMap) gives directly is deleted.** `tools/profile_run.py` and
`tools/venv_exec.py` stay because they are what Nsight launches. Every deleted piece is documented
below (what it did → where to get it now), and that table is repeated in both guides.

Findings that shaped this:
- Nsight has to *launch* the training: you don't start training and then attach. `profile_run.py` warms up and then runs 20
  steps inside `cudaProfilerStart/Stop` and an NVTX range `profiled`. `venv_exec.py` exists because the uv venv
  `python.exe` is a launcher whose environment variable Nsight drops (→ empty report / `No module named torch`).
- Most code is the **timing** side and stays (see "Kept" below). Only ~600 of ~4,300 lines duplicate Nsight.
- **Bug:** `.gitignore`'s `data/` also matches `hpc/data/`, so `hpc/data/{__init__,vision,text}.py` were
  never committed, and a fresh clone cannot import `hpc.data`.

## Deleted → where it comes from now

| Deleted | What it did | Get it now |
|---|---|---|
| `tools/profile.py --tool nsys` | nsys capture of 20 steady-state steps + `nsys stats` CSVs into a time-stamped folder | Guide: the same `nsys profile` + `nsys stats` commands, copy-paste; open `.nsys-rep` in the Nsight Systems GUI |
| `tools/profile.py --tool ncu` | picked the top-3 kernels from the latest nsys kernel summary, turned names into family regexes, ran one ncu pass per family, exported CSVs | nsys GUI → Stats System View → *CUDA GPU Kernel Summary* (sort by Time) → top 3 → family-regex rule in the guide → `ncu` command → Nsight Compute GUI |
| `tools/profile.py --tool torch` + `profile_run.py --torch-profiler` (HTA) | Perfetto trace, top kernel / CPU-op tables, GPU idle %, share of idle that is host-wait | nsys timeline: gaps in the *CUDA HW* row = GPU idle, and the NVTX `load` range above them = host wait. *CUDA GPU Kernel Summary* = top kernels; *CUDA API Summary* = CPU-side launch/sync cost. GPU busy ≈ total kernel time ÷ `profiled` range time (both in the `nsys stats` CSVs) |
| `tools/profile.py --tool bench` | N timed runs of one stage → `results/raw/variants.csv` | Not a profiler: the suites already contain every stage; ad hoc: `hpc.train --mode bench --suite <name> --repeat <r>` |
| `tools/profile.py --tool pyspy` | py-spy flamegraph of training + DataLoader workers | nsys can't show Python functions on Windows (checked in Verification 6), so the ResNet guide keeps one optional `py-spy record` command |
| `analysis/compare.py` | baseline-vs-final table: bench medians (matched by config hash) + "profile facts" (HTA idle %, top-3 nsys kernels, kernels launched) | Bench half → `analysis.tables` (per-model speedups, below). Profile facts → nsys *CUDA GPU Kernel Summary*: Time % column = top kernels, the sum of the Instances column = kernels launched; ÷ 20 = per step |
| `analysis/ncu.py` | from ncu raw CSV: tensor + SIMT FLOPs, DRAM bytes, arithmetic intensity, achieved TFLOPS, tensor-pipe %, SM/DRAM speed-of-light % | Nsight Compute GUI, Details page: *GPU Speed Of Light* (SM %, DRAM %), *Roofline* charts (hover a point → arithmetic intensity + achieved FLOP/s; tensor-core roofline for tensor kernels), *Compute Workload Analysis* (tensor pipe %), *Memory Workload Analysis* (DRAM GB/s) |
| `analysis/plots.py` `fig_kernel_roofline` (+ the `kernels`/`name` params of `fig_roofline`) | plotted baseline and final kernels on the *measured* roofline | Nsight Compute roofline screenshot, with the baseline report added via *Add Baseline* so both sets of points show. Caveat in the guide: ncu draws spec peaks at locked base clocks. `machine_roofline.png` (measured 50 W ceilings) stays for "what this laptop really reaches" |
| `tools/cold_cache_run.ps1` | elevated: `RAMMap -Et` (empty the file cache) then one cold bench repeat, ×3 | RAMMap GUI: *Empty → Empty Standby List*, then the bench command, ×3 (guide § RAMMap) |
| dependency `HolisticTraceAnalysis` | HTA library for the torch-profiler breakdowns | removed from `pyproject.toml`, `uv lock` |

**Kept, because Nsight does not provide it:** `hpc/timing.py` (non-perturbing per-phase times in every
suite row, over 60 s × repeats; it also emits the NVTX ranges nsys displays). `hpc/telemetry.py` (power limit, clocks and
throttle reasons that make each timing row valid). The microbenchmarks `tools/mb_*.py` and `tools/max_batch.py` (measured ceilings and
sweeps, not profiles). `analysis/tables.py`, and `analysis/plots.py` except the kernel roofline (all from suite
CSVs). Checks (`check_pipelines`, `smoke_configs`). `hpc/env.py` (pre-flight; `find_tool` prints the nsys/ncu paths).
Committed baseline torch/HTA outputs in `results/profiles/baseline/` stay as data.

## Steps

1. **Save this plan** verbatim to `docs/plan/2026-10-24-manual-profiling-guides.md`, and make CLAUDE.md link it as the
   current execution plan.
2. **Fix the ignore bug:** in `.gitignore`, change `data/` → `/data/`, then `git add hpc/data/` (staged; committed only when asked).
3. **Delete** per the table: `tools/profile.py`, `tools/cold_cache_run.ps1`, `analysis/compare.py`,
   `analysis/ncu.py`; `fig_kernel_roofline` and its two `GROUPS["final"]` entries; the params of `fig_roofline`;
   `run_torch_profiler` and `--torch-profiler`/`--out` in `tools/profile_run.py`; `HolisticTraceAnalysis`.
4. **Small edits**
   - `tools/profile_run.py` docstring: it is the Nsight launch target used by `docs/GUIDE_*.md`.
   - `tools/venv_exec.py`: the comment no longer cites `tools/profile.py`.
   - `analysis/tables.py`: `--baseline` takes one config per model (`--baseline resnet50/baseline bert/baseline`),
     and each row's speedup uses its own model's baseline. Today a mixed suite divides BERT rows by the ResNet baseline.
   - `configs/resnet50/baseline.toml:12`: change the comment to point at the guide's RAMMap section. This is a comment only, and the `config_hash` must not change.
5. **Write the two guides** (same skeleton; the BERT one has no RAMMap/py-spy sections and says why: SST-2 is a few MB, always cached, and the loader takes ~1 % of a step):
   1. *Once:* Nsight Systems + Compute installed; GPU counters for all users (NVIDIA Control Panel); RAMMap.
      If `nsys`/`ncu` are not on PATH: `uv run python -c "from hpc.env import find_tool; print(find_tool('nsys'))"`.
   2. *Every session:* `uv run python -m hpc.env --preflight`; nothing else running; run a stage's suite
      **before** profiling it (timing first; it also warms the Inductor cache for the compile stages).
   3. *Launch target* (the same for every tool): `$PY = uv run python -c "import psutil; print(psutil.Process().exe())"`,
      then `& $PY tools/venv_exec.py -m tools.profile_run --config configs/<model>/<stage>.toml --steps 20 --warmup-s 45`.
   4. *Output folder:* `results/profiles/<stage>/<model>/<nsys|ncu|rammap>/<YYYYmmdd-HHMM>/`, containing `raw/` (reports,
      git-ignored), `*.png` screenshots, exported `*.csv`, and `notes.md` (template: stage, date, `git rev-parse --short HEAD`,
      command, what you saw, numbers). Give a PowerShell snippet that creates it.
   5. *Nsight Systems:* the capture command (`-t cuda,nvtx,cuDNN,cublas --capture-range=cudaProfilerApi
      --capture-range-end=stop --cuda-memory-usage=true`, optional `--gpu-metrics-devices=all`). The `nsys stats` export
      (`cuda_gpu_kern_sum, cuda_gpu_mem_time_sum, cuda_gpu_mem_size_sum, cuda_api_sum, nvtx_sum`). In the GUI: which rows
      to read, zooming to 2 steps via the NVTX `step` range, the Stats System View, and a screenshot checklist.
   6. *Nsight Compute:* pick the top 3 from the kernel summary. Family-regex rule: strip template args and parameters, cut after
      `gemm`/`fprop`/`dgrad`/`wgrad`, because autotuning changes exact names. Capture with `ncu --nvtx --nvtx-include "profiled/"
      --kernel-name-base demangled -k "regex:<family>" --launch-count 1 --set full --target-processes all -o …`
      (target with `--steps 3 --warmup-s 20`), then open the `.ncu-repz`. Sections to read; *Add Baseline* for before/after;
      ncu locks clocks to base → use it for ratios and placement, never for durations.
   7. *Per-stage table:* one row per `stage*.toml` with the tool, what the screenshot must show, and what to record:

      | ResNet-50 stage | Tool | Evidence |
      |---|---|---|
      | baseline | nsys, ncu top-3, RAMMap, py-spy (opt.) | GPU idle while `load` runs on the main thread (~27 % of the step); per-step sync from `loss.item()`; pageable H2D; FP32 SIMT kernels, tensor pipe ≈ 0 |
      | 1a workers | nsys | `load` shrinks, GPU gaps shrink |
      | 1b prefetch | nsys | H2D on a second stream overlapping fwd/bwd; pinned memcpy |
      | 2a uint8_gpu | nsys | H2D bytes ÷ 4 (memcpy size summary); normalise kernel on the GPU |
      | 2b shards | RAMMap cold runs (timing) | per-file JPEGs vs shards from a cold NVMe |
      | 3a nosync | nsys | sync gone from the CUDA API row; CPU runs ahead of the GPU |
      | 3b tf32 | ncu top-3 | tensor-core kernels, tensor pipe > 0 |
      | 3c bf16 | nsys, ncu top-3 | BF16 kernels, autocast cast kernels, GEMM vs element-wise share → "why ~1.8× not 2×" |
      | 4a channels_last | nsys | NCHW↔NHWC transpose kernels gone from the kernel summary |
      | 4b compile | nsys | `triton_` fused kernels; kernels/step and launch gaps drop |
      | 4c fused_opt = final | nsys, ncu top-3 | `opt` range: foreach launches → fused kernel; "after" pair matching the baseline |

      | BERT stage | Tool | Evidence |
      |---|---|---|
      | baseline | nsys, ncu top-3 | per-step sync; `load` ≈ 1 % (not input-bound); FP32 SIMT GEMMs, tensor pipe ≈ 0 |
      | 2a pretokenized | nsys (opt.) | shorter `load`; the suite numbers carry this stage |
      | 3a nosync | nsys | sync gone |
      | 3b tf32 | ncu top-3 | tensor pipe > 0 |
      | 3c bf16 | nsys, ncu top-3 | BF16 GEMMs; softmax/LayerNorm stay FP32; cast kernels |
      | 4a sdpa | nsys | eager bmm+softmax+dropout+bmm per layer → one fused attention kernel |
      | 4b compile | nsys | fused GELU/LayerNorm/residual Triton kernels; kernels/step drops |
      | 4c fused_opt | nsys | AdamW launches collapse |
      | 5a dynamic_pad | nsys | GEMM time varies with batch length; recompiles show as CPU-only gaps (`$env:TORCH_LOGS="recompiles"`) |
      | 5b buckets = final | nsys, ncu top-3 | 4 distinct step lengths; "after" pair matching the baseline |

   8. *RAMMap (ResNet only):*
      - (a) After a warm run: File Summary → sort by Standby → screenshot showing that Food-101 is in RAM.
      - (b) Cold-cache timing from an elevated PowerShell. Run 3 repeats of `baseline` (suite `step1_cold`) and optionally `stage2b_shards` (suite `step2_cold`). Before each repeat: Empty → Empty Standby List, wait 5 s, then run `.venv\Scripts\python.exe -m hpc.train --config … --mode bench --suite <suite> --repeat <r> --set run.cache_state=cold`.
   9. *py-spy (ResNet baseline/1a, optional):* one `record --subprocesses` command → flamegraph SVG (decode vs resize vs to-tensor).
   10. *Rules + troubleshooting:*
       - Never quote throughput from a profiled run.
       - One profiler at a time.
       - Never commit `raw/`.
       - Empty report → you used `uv run` or the venv python instead of `$PY`.
       - `ERR_NVGPUCTRPERM` → enable GPU counters for all users (see "Once").
       - ncu matched nothing → compare your regex with the names in the log.
       - Slow compile stage → run its suite first or raise `--warmup-s`.
       - Time budget: ~1–1.5 h per model.
   11. *Appendix:* the "Deleted → where it comes from now" table.
6. **Docs in sync:**
   - `docs/RUNBOOK.md`:
     - §1.1, 1.2 and 1.6, the optional spot profiles in §3/§4, the "after" profiles in §5, and §6 → point to the guides.
     - `analysis.compare` → `analysis.tables --suite final --baseline resnet50/baseline bert/baseline`.
     - Update the troubleshooting rows and the §8 time budget.
   - `README.md`: the Running rows for profile, compare and cold-cache; the `tools/` line in Layout.
   - `CLAUDE.md`: the profiling bullet → "profile manually per `docs/GUIDE_<model>.md`; Nsight launches `tools/profile_run.py` through `tools/venv_exec.py`, never via `uv run`". The RUNBOOK sync rule also covers the guides.
   - Older `docs/plan/*` and `results/notes/*` stay as history.

## Verification

1. `git check-ignore -v hpc/data/vision.py` → no match; `git status` lists `hpc/data/` as new.
2. Grep `tools\.profile\b|tools/profile\.py|analysis\.compare|analysis\.ncu|cold_cache_run|torch-profiler|HolisticTraceAnalysis|fig_kernel_roofline`
   → no hits outside `docs/plan/` and `results/`.
3. `uv lock; uv sync`; `uv run python -c "import hpc.data, tools.profile_run, analysis.plots"`; `config_hash` of
   `resnet50/baseline` unchanged; `uv run python -m analysis.plots machine step1` still renders.
4. `uv run python -m analysis.tables --suite step1_baseline --baseline resnet50/baseline bert/baseline` → each
   model's rows are relative to its own baseline.
5. Run the guide commands literally as written. This is a dev check: outputs go to the scratchpad and are not data.
   - ResNet baseline nsys capture + `nsys stats` (CSV names match the guide).
   - One ncu family capture.
   - A BERT baseline nsys capture with `--steps 3`.
   - `ncu --list-sections` confirms the roofline sections (incl. tensor) named in the guide exist in `--set full`.
6. Check `nsys profile --help` for Python backtrace sampling on Windows. If it is supported, the guide uses it
   instead of py-spy and `py-spy` leaves `pyproject.toml`; otherwise py-spy stays as the one optional command.
7. Commit only when asked.
