# CLAUDE.md

## Plans

- Every approved plan is saved to `docs/plan/` as `YYYY-MM-DD-<slug>.md` (verbatim copy of the approved plan) before implementation starts.
- Study plan (design, rungs, metrics, protocol): [docs/plan/2026-10-18-project1-training-optimisation.md](docs/plan/2026-10-18-project1-training-optimisation.md)
- Current execution plan (all code first, evaluation later via `docs/RUNBOOK.md`): [docs/plan/2026-10-19-coding-first-variants.md](docs/plan/2026-10-19-coding-first-variants.md)
- Config layout (stage-named files): [docs/plan/2026-10-24-stage-named-configs.md](docs/plan/2026-10-24-stage-named-configs.md)

## Environment and running

- Env is uv-managed (`pyproject.toml` + `uv.lock`, Python 3.12). Run everything via `uv run python -m <module>` from the repo root; never `pip install` into `.venv` directly — add deps to `pyproject.toml` and `uv lock`.
- `uv` lives at `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe` if it is not on PATH yet.
- Run `tools/prepare_data.py` with `python -I` (isolated mode; it handles untrusted downloads).

## Benchmarking rules

- Benchmarks must pass `hpc.env.preflight` (AC power, reference power limit/mode). `--force` is for development only; results produced with it are not valid data.
- One experiment on the machine at a time — the input pipeline is CPU-bound, so anything else running contaminates results.
- Every optimisation is a new config file inheriting its parent; don't change a rung's behaviour in place after it has been measured.
- Config files are named after the proposal's stages: `configs/<model>/stage<N><letter>_<change>.toml` (stage 0 is `baseline.toml`, `final.toml` points at the last stage). Step 1 is finished: its diagnostic configs were removed (settings live in every `results/raw/step1_*.csv` row and in git history), except `configs/resnet50/step1/s0_replay_gpu.toml`, which the final matrix uses for the GPU-demand line. To run one stage's data under another stage's compute, compose inline in a suite: `"a.toml + b.toml[compute]"` (no overlay files).
- Commit result CSVs; never commit large traces (`*.nsys-rep`, `*.ncu-rep`, torch traces).
- Profile through `uv run python -m tools.profile --model <m> --variant <name> --tool <t>` (it launches the base
  interpreter directly so profilers see the real process; output folders are time-stamped, never overwritten).
- The evaluation procedure is `docs/RUNBOOK.md`; keep it in sync when commands or configs change.
