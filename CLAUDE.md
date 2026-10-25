# CLAUDE.md

## Plans

- Every approved plan is saved to `docs/plan/` as `YYYY-MM-DD-<slug>.md` (verbatim copy of the approved plan) before implementation starts.
- Study plan (design, rungs, metrics, protocol): [docs/plan/2026-10-18-project1-training-optimisation.md](docs/plan/2026-10-18-project1-training-optimisation.md)
- Current execution plan (all code first, evaluation later via `docs/RUNBOOK.md`): [docs/plan/2026-10-19-coding-first-variants.md](docs/plan/2026-10-19-coding-first-variants.md)
- Config layout (stage-named files): [docs/plan/2026-10-24-stage-named-configs.md](docs/plan/2026-10-24-stage-named-configs.md)
- Profiling by hand, suites only for timing (supersedes the scripted profiling in the plans above): [docs/plan/2026-10-24-manual-profiling-guides.md](docs/plan/2026-10-24-manual-profiling-guides.md)
- `hpc/` audit, unreached code paths removed: [docs/plan/2026-10-24-hpc-dead-code.md](docs/plan/2026-10-24-hpc-dead-code.md)
- One capture script instead of pasted snippets, step-by-step guide walkthroughs: [docs/plan/2026-10-25-capture-script.md](docs/plan/2026-10-25-capture-script.md)

## Environment and running

- Env is uv-managed (`pyproject.toml` + `uv.lock`, Python 3.12). Run everything via `uv run python -m <module>` from the repo root; never `pip install` into `.venv` directly — add deps to `pyproject.toml` and `uv lock`.
- `uv` lives at `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe` if it is not on PATH yet.
- Run `tools/prepare_data.py` with `python -I` (isolated mode; it handles untrusted downloads).

## Benchmarking rules

- Benchmarks must pass `hpc.env.preflight` (AC power, reference power limit/mode). `--force` is for development only; results produced with it are not valid data.
- One experiment on the machine at a time — the input pipeline is CPU-bound, so anything else running contaminates results.
- Every optimisation is a new config file inheriting its parent; don't change a rung's behaviour in place after it has been measured.
- Config files are named after the proposal's stages: `configs/<model>/stage<N><letter>_<change>.toml` (stage 0 is `baseline.toml`, `final.toml` points at the last stage). Step 1 is finished: its diagnostic configs, and the data sources and options only they used (`synthetic_cpu`, `replay_cpu`, BERT replay, `run.intra_op_threads`), were removed (settings live in every `results/raw/step1_*.csv` row and in git history), except `configs/resnet50/step1/s0_replay_gpu.toml`, which the final matrix uses for the GPU-demand line. To run one stage's data under another stage's compute, compose inline in a suite: `"a.toml + b.toml[compute]"` (no overlay files).
- Commit result CSVs; never commit large traces (`*.nsys-rep`, `*.ncu-rep`, torch traces).
- Suites are for timing only. Profiling captures run through `tools\capture.bat` (a thin PowerShell 5.1 wrapper,
  `tools/capture.ps1`, around the nsys/ncu/py-spy/RAMMap commands; reads only Nsight's own CSV exports), then the GUI, per
  `docs/GUIDE_resnet50.md` / `docs/GUIDE_bert.md`. The profilers launch `tools/profile_run.py` through `tools/venv_exec.py`
  on the base interpreter, never via `uv run` (the venv python is a launcher). Don't re-add Python code for what Nsight
  Systems/Compute show directly. Gate ncu with `--profile-from-start off`, not an NVTX range: backward kernels run on the
  autograd thread. `capture.ps1` must stay ASCII-only and 5.1-compatible (no `&&`, `??`, ternary; a one-row `Import-Csv`
  needs `@()` to have `.Count`); this machine blocks `.ps1` files, so always start it through the `.bat`.
- The evaluation procedure is `docs/RUNBOOK.md` (timing) plus the two guides (profiling); keep all three in sync when
  commands or configs change.
