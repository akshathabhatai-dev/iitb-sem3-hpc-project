---
name: quick-bench
description: Use for development runs and functional checks - "quick run", "does this config run", "smoke test", "test my change", "dry run the suite", "check the pipelines", "check the environment", or debugging a failing hpc.train / hpc.bench / smoke_configs run (pre-flight errors, Smart App Control DLL blocks, compile errors, OOM). Covers hpc/train.py, hpc/bench.py, hpc/env.py, tools/smoke_configs.py, tools/check_pipelines.py, tools/profile_run.py.
---

# Quick runs and smoke tests

None of these produce data. Anything run with `--force` is never data: never put it in a real suite name.

| Goal | Command | Output |
|---|---|---|
| One config, ~1 min | `uv run python -m hpc.train --config configs/<model>/<stage>.toml --mode bench --suite adhoc --force --set bench.warmup_min_s=2 bench.warmup_max_s=8 bench.plateau_span_s=2 bench.window_s=3 bench.min_steps=3` | row in `results/raw/<machine>/adhoc.csv`, traces in `results/raw/<machine>/runs/<run_id>/` (delete both afterwards) |
| Same, nothing kept | `--suite smoke` instead of `adhoc` | `results/raw/<machine>/smoke.csv`, `results/raw/<machine>/runs_smoke/` (git-ignored) |
| A composition | `--config "configs/resnet50/stage2b_shards.toml + configs/resnet50/stage4a_channels_last.toml[compute]"` | as above |
| Override one key | `--set compute.compile=reduce-overhead data.num_workers=4` (`section.key=value`, value parsed as JSON else string) | |
| Smoke gate, some configs | `uv run python -m tools.smoke_configs --only <substring> --skip-converge` (`--keep` keeps outputs, `--timeout` s, default 900) | `results/notes/smoke_summary.md`, failure logs in `results/raw/<machine>/smoke_failures/<name>.log` |
| Smoke gate, everything (~45-60 min) | `uv run python -m tools.smoke_configs` | same; includes a 20-step converge smoke of baseline/final per model |
| What a suite would run | `uv run python -m hpc.bench --suite <name> --dry-run` (add `--only <substr>` for one stage) | list of `r<repeat> <config>` still to run |
| Converge smoke | `uv run python -m hpc.train --config <cfg> --mode converge --epochs 1 --max-steps 20 --eval-limit 256 --force` | `results/raw/<machine>/converge_smoke.csv` |
| Pipeline correctness (no args) | `uv run python -m tools.check_pipelines` | exit 0 required; sample grids in `results/figures/<machine>/checks/` |
| Environment | `uv run python -m hpc.env --check` (smoke tests), `--preflight` (gate verdict), `--fingerprint`, `--record-reference` | `results/machine/<machine>/smoke.json`; reference in `results/machine/<machine>/reference.json` |
| Profiling target without a profiler | `uv run python -m tools.profile_run --config <cfg> --steps 3 --warmup-s 10` | |

A filtered smoke run overwrites the committed `results/notes/smoke_summary.md` with the subset: restore it with
`git checkout results/notes/smoke_summary.md` unless the full gate ran. Read the summary or the failure log, not the
smoke CSV.

## Reading failures

- `PreflightError: Pre-flight failed: not on AC power` / `power mode ... != reference` / `GPU power limit ... below
  the AC range`: the machine state, not the code. Dev runs: add `--force`. Real runs: the user fixes AC / power mode.
  `no reference recorded`: `uv run python -m hpc.env --record-reference` (on AC).
- `ImportError ... pyarrow ... An Application Control policy has blocked this file` (every BERT config) or
  `InductorError ... DLL load failed while importing cuda_utils` (every compile stage): Smart App Control. No code fix;
  docs/GUIDE_bert.md section 8.
- `torch.compile` errors after a driver/PyTorch update: delete `%USERPROFILE%\.cache\hpc-train-opt\` (ask first).
- `compile requested but no graph compiled` (smoke): the compile path was not reached. `no token accounting`: BERT row
  without `tokens_per_s`. `ValueError: unknown data.source`: a typo in `[data] source`.
- `recompiles_in_window` > 0 in a row: warmup missed a shape (BERT dynamic padding).
- CUDA OOM: batch sizes are fixed (ResNet 64, BERT 32); something else holds VRAM (`nvidia-smi`).
- `hpc.bench` skipping everything: the `(config_hash, repeat)` pairs are already in the suite CSV (suite-composition skill).
