# Per-machine results: every machine benches, skips and compares only its own runs

## Context

All timing rows go to one shared `results/raw/<suite>.csv` that has no machine column. `hpc.bench` skips a run
when its `(config_hash, repeat)` pair is already in that file ([hpc/bench.py:41-48](hpc/bench.py#L41-L48)). So when
a second laptop pulls the repo and runs `hpc.bench --suite stages --only resnet50/baseline`, it prints
"0 runs to go (5 already done)" and measures nothing. The same thing happens in the comparisons:
`analysis.tables` (step x, vs baseline), `query_results`, `capture.ps1`'s "Before -> after" and `plots` would mix
one machine's numbers with the other's. The machine state is also shared, though it belongs to one laptop:
`results/machine/reference.json` (pre-flight power mode and power limit) and `ceilings.json` (`% peak`, rooflines).

Goal: work out which machine is running, and keep each machine's data in its own folder. A new machine then
records its own reference and ceilings, runs every stage itself, and its tables and profiles compare only against
its own runs. Decided with the user: **per-machine folders** (no shared CSV, so git merges between the two
laptops never conflict) and a **readable hardware slug** as the machine name (no hostname in git).

## Machine identity: new `hpc/machine.py`

- `machine_id()` (cached with `lru_cache`): `<gpu>_<cpu>_<h4>`, e.g. `rtx4060-laptop_i7-13620h_3f9a`.
  - GPU name from `pynvml.nvmlDeviceGetName` (no torch import; `"cpu-only"` if NVML fails), slugged: drop
    `NVIDIA`/`GeForce`/`GPU`, lowercase, spaces to `-`.
  - CPU from `hpc.env.cpu_name()` (move it here, since `env` already imports heavy things), model token only
    (`i7-13620H`, `Ryzen 7 7840HS`).
  - `h4` = first 4 hex digits of the SHA-1 of `platform.node()`. This tells two identical laptops apart without
    putting the hostname in the repo.
  - Override: the `HPC_MACHINE` env var, if set, is used as-is (for example to merge two names of one laptop).
- `raw_dir()` = `RESULTS/"raw"/machine_id()`, `machine_dir()` = `RESULTS/"machine"/machine_id()`,
  `summary_dir()`, `profiles_dir()`.
- `python -m hpc.machine` prints the id (used by `capture.ps1`). `--describe` prints GPU, CPU, OS and RAM.
- Add `machine` to the fingerprint (`hpc/env.py` `fingerprint()`) and to `FINGERPRINT_KEYS` in `hpc/train.py`.
  Every row then names its machine, even when it is copied into someone else's file.

## Paths: one mechanical swap

Replace `RESULTS / "raw"` with `raw_dir()` and `RESULTS / "machine"` with `machine_dir()` everywhere they are used:
- `hpc/bench.py` (`done_pairs`, which now reads only this machine's CSV. That is the actual fix),
  `hpc/train.py` (suite CSV, `runs/`, `runs_smoke/`, converge CSVs, `peak_tflops` ceilings),
  `hpc/env.py` (`MACHINE`/`REFERENCE_FILE`, `smoke.json`).
- `analysis/tables.py` (`compute`, `same_settings`, `stage_report`, summary output to `results/summary/<machine>/`),
  `analysis/plots.py` (machine_* CSVs, ceilings, figures to a per-machine subfolder).
- `tools/query_results.py`, `tools/smoke_configs.py`, `tools/max_batch.py`, `tools/build_shards.py`, `tools/mb_*.py`.
- `tools/capture.ps1`: read `$Machine = uv run python -m hpc.machine` once. Profiles go to
  `results\profiles\<machine>\<stage>\<model>\<tool>\<ts>\` (`Get-LatestCapture` searches only this machine, so
  Before -> after compares like with like), the cold-cache paths become `results\raw\<machine>\...`, and the
  notes.md header carries a `machine:` line.
- `analysis.tables` and `tools.query_results` get `--machine <id>` (default: this machine) to read another
  laptop's results on purpose. `query_results --list` lists the machine folders that exist.

## Pre-flight on a new machine

- No `results/machine/<id>/reference.json` means pre-flight fails with "run `python -m hpc.env --record-reference`".
  This is the existing message, now naming the per-machine file. The new machine records its own power mode.
- `record_reference`: derive `min_ac_power_limit_w` as `min(observed idle limit) - 2` instead of the hard-coded
  33 W, which only fits this laptop (this laptop's 35 W gives the same 33).
- Portability ("another OS"): `on_ac_power()` uses `psutil.sensors_battery()` off Windows (no battery counts as AC),
  `power_mode()` returns `"n/a"` off Windows, and `cpu_name()` falls back to `platform.processor()`. Benchmarks still
  go through the same gate. Profiling (`capture.ps1`) stays Windows-only.
- `ceilings.json` is per machine: a new laptop runs the `mb_*` microbenchmarks itself (RUNBOOK step 0). Until then
  `% peak` is blank (`peak_tflops` already returns None when the file is missing).

## Migrating the existing data (this laptop)

1. Check that this laptop produced the rows: the `gpu` column of `stages.csv` should equal the current GPU.
2. `git mv` every tracked `results/raw/*.csv` and `results/raw/runs/` into `results/raw/<this id>/`,
   `results/machine/{reference,ceilings}.json` into `results/machine/<this id>/`, `results/profiles/<stage>/` into
   `results/profiles/<this id>/<stage>/`, and `results/summary/*` into `results/summary/<this id>/`. Move the
   untracked `smoke.json` with a plain move.
3. Backfill a `machine` column in the moved suite CSVs (all rows = this id). This is a one-off pandas edit. Every
   other column, and every `config_hash`, stays as it is, so nothing re-runs here.
4. `.gitignore`: `results/raw/smoke.csv` becomes `results/raw/*/smoke.csv` (likewise `converge_smoke.csv`,
   `runs_smoke/`, `smoke_failures/`, `results/machine/*/smoke.json`). The `results/profiles/**/raw/` rule already
   matches.

## Docs (`docs-sync` skill)

- Path updates (`results/raw/<suite>.csv` becomes `results/raw/<machine>/<suite>.csv`, likewise machine/profiles)
  in `docs/RUNBOOK.md`, `docs/GUIDE_resnet50.md`, `docs/GUIDE_bert.md`, `README.md`, `CLAUDE.md`, and the
  `results-query`, `quick-bench`, `suite-composition` and `profiling-capture` skills. Add a RUNBOOK "new machine"
  section: `hpc.env --check`, `--record-reference`, `mb_*` ceilings, then the stages suite.
- `results/profiles/MANIFEST.md` paths. Leave the old dated plans alone (historical).
- Save this plan as `docs/plan/2026-11-14-per-machine-results.md` and add a line to CLAUDE.md's Plans list.

## Verification

1. `uv run python -m hpc.machine --describe` prints this laptop's id.
2. `uv run python -m hpc.bench --suite stages --only resnet50/baseline --dry-run` still says 0 to go, 5 done
   (migration kept the hashes).
3. `HPC_MACHINE=other-test uv run python -m hpc.bench --suite stages --only resnet50/baseline --dry-run` says
   5 runs to go: a different machine is not skipped. Running it for real stops at pre-flight with the
   record-reference message (no reference for `other-test`). Delete the test folder afterwards.
4. `uv run python -m analysis.tables --stage resnet50/stage1b_prefetch` prints the same numbers as before migration.
   With `HPC_MACHINE=other-test` it prints "not measured yet".
5. `uv run python -m tools.query_results --list` and `--suite stages --summary` read the moved files.
6. `uv run python -m tools.smoke_configs` passes (functional gate). Smoke outputs land in the ignored per-machine
   paths, and `git status` shows no smoke files.
7. `tools\capture.bat` dry run (`-DryRun`) prints a capture folder under `results\profiles\<machine>\`.
