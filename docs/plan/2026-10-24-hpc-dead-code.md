# Plan — Audit of `hpc/`: every file stays, unreached code paths go

## Context

After profiling moved to Nsight (`docs/plan/2026-10-24-manual-profiling-guides.md`), the user asked whether
everything in `hpc/` is still needed (telemetry, StepTimer, env, bench, …). I read all 12 modules (1,835 lines)
and traced every function and config value to its callers in `hpc/`, `tools/`, `analysis/` and `configs/`.

**Every file is needed.** Together they form the path the suites' timing depends on:
- `hpc.bench` starts one `hpc.train` process per run.
- `hpc.train` uses `config` (inheritance, hash), `env` (pre-flight, fingerprint), `telemetry` (power/clock/throttle
  validity), `timing` (per-phase times, NVTX), `precision`, `models`, `data/` (pipelines) and `results` (CSV rows).

None of it duplicates Nsight: these files measure speed over 60-s windows × repeats under the thermal protocol.
Inside them, a few code paths are reached by no remaining config or tool. The user chose to remove the clearly
dead ones and the Step-1-only options, and to **keep FP16 + GradScaler** for the optional BF16-vs-FP16 experiment.

| File | Verdict | Used by |
|---|---|---|
| `__init__.py`, `bench.py`, `config.py`, `models.py`, `results.py`, `telemetry.py`, `timing.py`, `precision.py` | all code used | suites, `hpc.train`, microbenchmarks, `profile_run` |
| `env.py` | all used except one smoke test | pre-flight, fingerprint, `--record-reference`, `--check`, `find_tool` (guides) |
| `train.py` | all used except `run.intra_op_threads` | bench + converge, `tools/` |
| `data/__init__.py`, `vision.py`, `text.py` | all used except Step-1-only sources and `time_decode` | every stage's pipeline |

## Changes

1. **Save this plan** verbatim to `docs/plan/2026-10-24-hpc-dead-code.md`, and add one CLAUDE.md line linking it. The
   CLAUDE.md Step-1 sentence becomes "its diagnostic configs, and the data sources only they used, were removed".
2. **Clearly dead**
   - `hpc/data/vision.py`: delete `time_decode()` and its now-unused `import time` (`tools/mb_decode.py` times
     decoding itself).
   - `hpc/env.py`: delete `_smoke_decode_jpeg_cuda` and its `SMOKE_TESTS` entry. It checked nvJPEG GPU decode
     for the never-built stretch rung; its Step-0 result stays in `results/machine/smoke.json`.
3. **Step-1-only options.** These were used only by the deleted Step-1 diagnostic configs (S1 rows, `d0_naive_1thread`). Kept:
   `synthetic_gpu` (`tools/max_batch.py`, both models) and ResNet `replay_gpu` (`configs/resnet50/step1/s0_replay_gpu.toml`,
   used by `final_matrix` and `tools/mb_thermal.py`).
   - `hpc/data/__init__.py` `Replay`: GPU-only, i.e. drop the `on_gpu`/`pinned` params and keep the docstring's
     reason (real data, not random) for S0.
   - `hpc/data/vision.py`: `SyntheticBatches` becomes GPU-only (drop `on_gpu`/`pinned`). `make_source` accepts
     `synthetic_gpu`, `replay_gpu`, `files`, `shards`. `build_loader` takes per-file reads for `("files", "replay_gpu")`.
     Update the docstring source list.
   - `hpc/data/text.py`: `SyntheticText` becomes GPU-only. Remove the replay branch from `make_source` and
     `build_loader`. `make_source` validates the source (`on_the_fly`, `pretokenized`, `synthetic_gpu`; anything else
     raises `ValueError`, like `vision.py`), because the old fall-through silently treated any unknown source as
     `pretokenized`. Update the docstring source list.
   - `hpc/train.py` `Trainer`: drop the `run.intra_op_threads` lines (`tools/mb_cpu_threads.py` sets threads itself).
   - Keep the Step-1 labels in `analysis/plots.py`: they label the committed CSV rows, not code.
4. No config file changes, so no `config_hash` changes. FP16 (`precision.py`, `Trainer.scaler`) is untouched.

## Verification

1. Before editing, dump `{spec: config_hash}` for every config and suite entry (scratchpad script). After the edits,
   compare: they must be identical.
2. Grep `time_decode|_smoke_decode_jpeg_cuda|synthetic_cpu|replay_cpu|intra_op_threads` in `hpc tools analysis configs docs/RUNBOOK.md docs/GUIDE_* README.md` → no hits.
3. Imports: `uv run python -c "import hpc.train, hpc.bench, hpc.env, tools.max_batch, tools.mb_thermal, tools.check_pipelines, tools.smoke_configs"`.
4. `uv run python -m hpc.bench --suite <s> --dry-run` for all 4 suites.
5. Functional checks (dev only, `--force`, nothing else running):
   - `uv run python -m tools.smoke_configs --only resnet50 --skip-converge`. This covers files, shards, replay_gpu,
     the prefetcher, every precision and compile.
   - For synthetic_gpu, call `tools.max_batch.try_batch(load("configs/resnet50/baseline.toml"), 8)` directly. Don't
     run the CLI: it would append to the committed `results/raw/max_batch.csv`.
   - BERT can't run while Smart App Control blocks pyarrow. Instead, check that `text.make_source` raises
     `ValueError` for `source = "replay_cpu"` before touching data (the source check comes first).
   - If the smoke run rewrites `results/notes/smoke_summary.md` with a ResNet-only list, restore it.
6. Commit only when asked.
