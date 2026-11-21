# Training-performance optimisation on an 8 GB laptop GPU

HPC for AI/ML capstone — **Project 1** (DL training optimisation) with **Project 5**
(data pipeline) as the first optimisation axis. Plan: [docs/plan/2026-10-18-project1-training-optimisation.md](docs/plan/2026-10-18-project1-training-optimisation.md).

Workloads: ResNet-50 (timm `resnet50.a1_in1k`) fine-tuned on Food-101, and BERT-base-uncased on SST-2.
Every optimisation is a config file whose diff from its parent *is* the optimisation (`configs/`).
`configs/<model>/baseline.toml` (naive) and `configs/<model>/final.toml` (all optimisations) are the named
variants to profile and compare. **How to run the evaluation: [docs/RUNBOOK.md](docs/RUNBOOK.md).**

Config files follow the stages of the [proposal](docs/HPC-Capstone-Proposal.pdf), one file per change
(`configs/<model>/stage<N><letter>_<change>.toml`, each inheriting the one before):

| Proposal stage | ResNet-50 | BERT |
|---|---|---|
| 0 Baseline | `baseline` | `baseline` |
| 1 Data loading | `stage1a_workers`, `stage1b_prefetch` | (workers come with stage 2a) |
| 2 Moving & storing data | `stage2a_uint8_gpu`, `stage2b_shards` | `stage2a_pretokenized` |
| 3 Number precision | `stage3a_nosync`, `stage3b_tf32`, `stage3c_bf16` | `stage3a_nosync`, `stage3b_tf32`, `stage3c_bf16` |
| 4 Fewer, bigger GPU ops | `stage4a_channels_last`, `stage4b_compile`, `stage4c_fused_opt` | `stage4a_sdpa`, `stage4b_compile`, `stage4c_fused_opt` |
| 5 Padding | — | `stage5a_dynamic_pad`, `stage5b_buckets` (alternatives on top of 4c) |

`final.toml` points at the last stage. `configs/resnet50/step1/s0_replay_gpu.toml` (one real batch
replayed from GPU memory) is the one Step-1 diagnostic still used: it measures the GPU's demand in the
final matrix. The other Step-1 diagnostics are finished and were removed; their settings are in every
`results/raw/<machine>/step1_*.csv` row and in git history. `configs/suites/` lists what runs together; the
data × compute matrix composes configs inline, e.g. `"stage1b_prefetch.toml + stage4a_channels_last.toml[compute]"`.

## Setup (Windows 11, NVIDIA GPU)

```powershell
winget install --id=astral-sh.uv -e          # once
uv sync --frozen                             # exact locked env: Python 3.12, torch 2.14.1+cu130, triton-windows 3.8
uv run python -I tools/prepare_data.py       # Food-101 (~5 GB), SST-2, model weights -> data/ (git-ignored)
uv run python -m tools.build_shards          # pre-resized WebDataset shards (one-off, ~12 min)
uv run python -m hpc.env --check             # smoke tests -> results/machine/<machine>/smoke.json
```

Without uv: `uv export --frozen > requirements.lock` and `pip install -r requirements.lock` into any Python 3.12 env (e.g. conda).

Benchmark prerequisites (the harness refuses to run otherwise):
AC power; Windows *Power mode = Best performance*; reference recorded once with
`uv run python -m hpc.env --record-reference`; NVIDIA Control Panel *CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback*.
Profiling additionally needs Nsight Systems/Compute and GPU performance counters enabled for all users
(see the guides' §1).

## Running

Every command below is also a `make` target (GNU Make, `choco install make`): `make help` lists each target with
its parameters and a one-line usage, e.g. `make bench-one MODEL=bert STAGE=stage3c_bf16`, `make suite SUITE=stages ONLY=resnet50/stage1b_prefetch`.

| What | Command |
|---|---|
| Machine model (roofline, PCIe, decode, thermal, CPU threads) | `uv run python -m tools.mb_roofline` · `tools.mb_pcie` · `tools.mb_decode` · `tools.mb_thermal` · `tools.mb_cpu_threads` |
| BERT padding waste per padding policy (SST-2, CPU only) | `uv run python -m tools.mb_padding` |
| One benchmark run | `uv run python -m hpc.train --config configs/resnet50/baseline.toml --mode bench --suite adhoc` |
| Time stages (suite `stages`: every stage × 5 runs; resumable) | `uv run python -m hpc.bench --suite stages --only resnet50/stage1a_workers` (one stage; no `--only` = all, interleaved; also `--suite final_matrix`) |
| Convergence run | `uv run python -m hpc.train --config configs/resnet50/baseline.toml --mode converge --epochs 5` |
| Max batch per precision | `uv run python -m tools.max_batch --config configs/resnet50/baseline.toml --precision fp32_ieee` |
| Look up results (per run + mean/spread per config) | `uv run python -m tools.query_results --suite stages --config resnet50/` (`--list`, `--summary`, `--cols …`, `--list-cols`) |
| What a change bought (vs the stage it inherits) / the whole table | `uv run python -m analysis.tables --stage resnet50/stage1a_workers` / `uv run python -m analysis.tables` (`step x`, `vs baseline`) |
| Analysis-PDF figures for a stage and the stages it inherits (same set for every stage) | `uv run python -m analysis.stage_figures resnet50/stage3a_nosync` (`--stability-last N`, `--machine`, `--out`, `--price-per-hour`; incl. latency, batch-scaling, cost and Amdahl curves; the worker-count choice is `analysis.plots data`) → `results/figures/<machine>/stages_<model>_<stage>/` |
| Glossary of every term in the analysis PDFs (full form, what it measures, better when) | `uv run python -m tools.glossary` (`--no-pdf`) → [docs/analysis_terms_glossary.md](docs/analysis_terms_glossary.md) + `.pdf`; terms live in `tools/glossary_terms.py` |
| Profile a stage (Nsight Systems / Compute, py-spy), then read it in the GUI | `tools\capture.bat -Stage baseline -Tool nsys` (also `-Tool ncu`, `-Tool pyspy`, `-Tool compare`, `-Model bert`); walkthroughs: [docs/GUIDE_resnet50.md](docs/GUIDE_resnet50.md) · [docs/GUIDE_bert.md](docs/GUIDE_bert.md) |
| Cold-cache run (elevated window, RAMMap) | `tools\capture.bat -Stage baseline -Tool cold -RamMap "<path to RAMMap.exe>"` ([GUIDE_resnet50.md](docs/GUIDE_resnet50.md) §7b) |
| Pipeline correctness checks (run before timing the stages, RUNBOOK §3) | `uv run python -m tools.check_pipelines` |
| Smoke-test every config | `uv run python -m tools.smoke_configs` |

## Measurement protocol

Fresh process per run; warmup until SM clock and temperature plateau (≥ 45 s; the Step 0 thermal run found the GPU
power-capped from ~10 s, with no thermal decay); timed window ≥ 60 s and ≥ 100 steps;
CUDA-event phase timing read back after the window (no per-step syncs added); 5 interleaved repeats for headline
numbers; every row records git SHA, config hash, versions, pre-flight state and a telemetry summary.

## Layout

```
hpc/        harness: env (pre-flight, smoke tests), telemetry, timing, precision, models, data/, train, bench
tools/      microbenchmarks, data preparation, checks; capture.bat/.ps1 (profiling captures);
            profile_run.py + venv_exec.py (what the profilers launch)
configs/    <model>/: baseline, one TOML per proposal-stage change (inherits its parent), final;
            resnet50/step1/: the GPU-demand diagnostic; suites/: what runs together
results/    raw/ CSVs (committed), machine/ ceilings + smoke results, profiles/ (large traces git-ignored)
docs/       RUNBOOK (timing), GUIDE_resnet50 / GUIDE_bert (profiling), PROFILING_CONCEPTS (course notes applied to
            the profiles), QA_resnet50 (the evaluation as Q&A, stage by stage), analysis_terms_glossary (every
            term in the analysis PDFs; tools.glossary), project analysis, approved plans (docs/plan/)
```
