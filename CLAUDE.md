# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Training-throughput study on an 8 GB laptop GPU: ResNet-50 (timm) on Food-101. Every
optimisation is a config file whose diff from its parent *is* the optimisation. Full command table: `README.md`.

## Skills (`.claude/skills/`): load the matching one instead of rereading code and docs

- Questions about measured results: `results-query` (`tools/query_results.py`; never Read `results/raw/<machine>/*.csv`).
- New or changed stage config: `add-stage`.
- Dev runs, smoke tests, pipeline/env checks, reading failures: `quick-bench`.
- Profiling captures, or editing `tools/capture.ps1` / `profile_run.py` / `venv_exec.py`: `profiling-capture`.
- Writing suites, compositions, what re-runs or is skipped: `suite-composition`.
- After any change to a command, config or suite, and for every approved plan: `docs-sync`.
- Explaining a profile, timeline row, kernel metric or speedup in course terms: `docs/PROFILING_CONCEPTS.md` (distilled
  from the notes PDFs in `D:\iitb\Sem3- HPC\notes`, cited by section). Read it before the PDFs; add what it lacks.
- Defining a metric or term from the analysis PDFs (full form, what it measures, higher/lower better):
  `docs/analysis_terms_glossary.md`. New terms go in `tools/glossary_terms.py`, then `uv run python -m tools.glossary`.

## Environment and running

- Env is uv-managed (`pyproject.toml` + `uv.lock`, Python 3.12). Run everything via `uv run python -m <module>` from the repo root; never `pip install` into `.venv` directly — add deps to `pyproject.toml` and `uv lock`.
- `uv` lives at `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe` if it is not on PATH yet.
- Run `tools/prepare_data.py` with `python -I` (isolated mode; it handles untrusted downloads).
- No unit tests or linter: the functional gate is `uv run python -m tools.smoke_configs` (details: `quick-bench`).

## Hard rules

- Benchmarks must pass `hpc.env.preflight`; anything run with `--force` is never valid data.
- One experiment on the machine at a time (the input pipeline is CPU-bound; other load contaminates results).
- Never change a measured rung in place: every optimisation is a new `configs/<model>/stage<N><letter>_<change>.toml` inheriting its parent.
- Commit result CSVs; never commit large traces (`*.nsys-rep`, `*.ncu-rep`, torch traces).
- Suites are for timing only; profiling is `tools\capture.bat` + the Nsight GUI, and no Python is re-added for what Nsight shows.
- `docs/RUNBOOK.md` (timing) and `docs/GUIDE_resnet50.md` (profiling) are the evaluation procedure; keep them in sync.
- Step-1 diagnostics are removed except `configs/resnet50/step1/s0_replay_gpu.toml` (GPU-demand line of the final matrix); their settings live in `results/raw/<machine>/step1_*.csv` rows and git history. No overlay files: compose inline in suites.
- BERT was removed (configs, `hpc/data/text.py`, `tools/mb_padding.py`, `docs/GUIDE_bert.md`, the `transformers` /
  `datasets` deps); its measured rows, figures and profiles stay in `results/` and git history as records only.

## Architecture

- `hpc/config.py`: TOML configs with `inherits` (string or list, deep-merged; `meta` stripped). `load()` also
  accepts inline compositions `"a.toml + b.toml[compute]"`, where `[section]` keeps only that table. `config_hash`
  (SHA-1 of everything except `meta`) is the identity of a run: `hpc.bench` skips `(config_hash, repeat)` pairs
  already in `results/raw/<machine>/<suite>.csv`, so renaming a file keeps its rows, but changing any resolved key re-runs it.
- `hpc/machine.py`: `machine_id()` = `<gpu>_<cpu>` slug (`HPC_MACHINE` overrides); `raw_dir()`, `machine_dir()`,
  `summary_dir()`, `profiles_dir()` put every result under `results/<kind>/<machine>/`, so each machine benches,
  skips and compares only its own runs, and keeps its own pre-flight reference and ceilings.
- Config tables: `[run]` (model, batch, lr, seed), `[data]` (source, workers, pinning, transfer, prefetcher),
  `[compute]` (precision, channels_last, compile, cudnn_benchmark, sync_every_step, fused_optimizer), `[bench]`
  (warmup/window protocol). Only `baseline.toml` is a full config; every stage overrides a few keys.
- `hpc/train.py`: one `Trainer` for every stage, with two modes. `bench` runs the first step (compile/autotune,
  FLOPs counted eagerly), warms up until `plateaued()` (SM clock and temperature agree across half-windows), then
  runs a timed window with `StepTimer` (CUDA events per phase, read back after the window so no syncs are added)
  plus NVML `Telemetry`, and appends one wide row (fingerprint + preflight + flattened config + metrics). `converge`
  trains with an LR schedule and writes to `results/raw/<machine>/converge.csv`. `--set section.key=value` overrides keys.
- `hpc/bench.py`: runs a suite (`configs/suites/<name>.toml`: `configs`, `repeats`, `warm_cache`, cooldown
  settings, `extra_args`) round-robin across configs, one fresh `hpc.train` subprocess per run, with a GPU
  cooldown gate between runs. `--only <substr>` keeps matching configs (how `stages` is timed one stage at a time).
  `analysis/tables.py` turns a suite into per-config medians, `step x` (vs the nearest ancestor in the suite, via
  `hpc.config.ancestors`) and `vs baseline`.
- `hpc/data/`: `make_source(cfg, split)` returns `(cpu_iterator, to_device)` from `vision.py` (per-file JPEG /
  WebDataset shards / replay; `ToDevice` handles the uint8-on-GPU transfer and normalisation; `StreamPrefetcher`).
  `Replay` reuses one real batch held on the GPU to measure GPU demand: random synthetic data draws more power on
  the power-capped GPU and runs at lower clocks.
- `hpc/precision.py` maps `compute.precision` (`fp32_ieee`, `tf32`, `bf16`, `fp16`) to backend flags (only the new
  `fp32_precision` API; never mix in legacy `allow_tf32`), autocast and the grad scaler; `hpc/env.py` does
  pre-flight, the environment fingerprint and smoke tests; `hpc/timing.py` provides NVTX ranges (named `load`,
  `h2d`, `fwd`, `bwd`, `opt`; the profiling guides rely on these names).
- `tools/`: microbenchmarks (`mb_*`), data prep, `max_batch`, smoke and pipeline checks, `query_results`, `glossary`
  (renders `glossary_terms.py` to `docs/analysis_terms_glossary.md` / `.pdf` via headless Edge), and the
  profiling launcher (`capture.ps1` -> `profile_run.py` via `venv_exec.py`). `analysis/` builds tables and plots
  from `results/raw/<machine>/*.csv`; `analysis/stage_figures.py` draws the same data figures for every stage's
  analysis PDF (target stage + its measured ancestors, numbers via `analysis.tables.compute`).

## Plans

- Every approved plan is saved verbatim to `docs/plan/YYYY-MM-DD-<slug>.md` before implementation starts (`docs-sync`).
- Study plan (design, rungs, metrics, protocol): [docs/plan/2026-10-18-project1-training-optimisation.md](docs/plan/2026-10-18-project1-training-optimisation.md)
- Current execution plan (all code first, evaluation later via `docs/RUNBOOK.md`): [docs/plan/2026-10-19-coding-first-variants.md](docs/plan/2026-10-19-coding-first-variants.md)
- Config layout (stage-named files): [docs/plan/2026-10-24-stage-named-configs.md](docs/plan/2026-10-24-stage-named-configs.md)
- Profiling by hand, suites only for timing (supersedes the scripted profiling in the plans above): [docs/plan/2026-10-24-manual-profiling-guides.md](docs/plan/2026-10-24-manual-profiling-guides.md)
- `hpc/` audit, unreached code paths removed: [docs/plan/2026-10-24-hpc-dead-code.md](docs/plan/2026-10-24-hpc-dead-code.md)
- One capture script instead of pasted snippets, step-by-step guide walkthroughs: [docs/plan/2026-10-25-capture-script.md](docs/plan/2026-10-25-capture-script.md)
- One `stages` suite (every stage × 5 runs, timed stage by stage with `hpc.bench --only`) replaces step2_data / step3_compute / final; each change's speedup over the stage it inherits (`analysis.tables --stage`) and a profile Before -> after in every nsys notes.md: [docs/plan/2026-11-10-stages-suite-speedup.md](docs/plan/2026-11-10-stages-suite-speedup.md)
- Stage 1b's copy never overlapped: `StreamPrefetcher` waits before queuing the next copy (Apex order), `StepTimer` launches a tiny kernel before its first event (a timing event after `loss.item()` queued behind the upload); the 5 pre-fix 1b rows moved to `results/raw/<machine>/stages_1b_waitstream.csv`, 1b re-timed: [docs/plan/2026-11-14-stream-prefetcher-wait-order.md](docs/plan/2026-11-14-stream-prefetcher-wait-order.md)
- Results per machine (`hpc/machine.py`, `results/<kind>/<machine>/`): a second laptop no longer skips runs or compares against the first one's; existing data split by GPU and commit author (RTX 3000 Ada vs RTX 4060): [docs/plan/2026-11-14-per-machine-results.md](docs/plan/2026-11-14-per-machine-results.md)
