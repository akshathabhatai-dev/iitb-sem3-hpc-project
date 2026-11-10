# Plan — One `stages` suite, measured stage by stage; each change's speedup and profile before -> after

## Context

The user wants to see what each toml change bought, as in "run the code several times before the change and after it,
and compare the averages". Decisions taken with the user:

- **One suite, `stages`, with every stage toml of both models.** It replaces `step2_data`, `step3_compute` and
  `final`. Those three only existed as review checkpoints, plus `final` re-measuring headline stages. `final_matrix`
  stays: it's a different experiment (data level × compute level compositions, plus the GPU-demand line).
- **5 repeats per stage.** Each run is a fresh process that warms up to a steady clock and temperature, then times a
  60 s window of ≥ 100 steps. A stage's time is the median of its 5 runs, with the spread (cv) reported.
- **Measured progressively**, stage by stage: baseline, then stage1a, … The user times a stage, sees its speedup,
  profiles it, then moves on. The bench already skips `(config_hash, repeat)` pairs it has, so re-running the suite
  only runs the newly added stage. A `--only` flag does this without commenting lines out of the suite file. Running
  the whole suite at once (overnight, interleaved) still works without `--only`.
- **Per change: speedup = median(stage) ÷ median(its parent)**, the parent being the stage its toml `inherits` (or the
  nearest ancestor measured). Plus the profile before -> after, which *explains* the speedup. Speed never comes from
  profiled runs: profiler overhead is ~10 % at baseline (873–887 ms profiled vs 796 ms in the suite) and shrinks as the
  kernel count drops, so profiled ratios would overstate later stages.
- **Trade-off of going stage by stage:** a stage and its parent are measured in different sessions, not interleaved, so
  between-session drift enters the ratio. It's expected to be small: the GPU is power-capped, not thermally limited
  (Step 0); pre-flight (AC, power mode) and the cache warm-up run every session. **Drift check, for free:** the
  baseline was already measured in Step 1 (`step1_replay` `r0_naive`, same config hash, ~80 img/s). If the `stages`
  baseline agrees within ~2–3 %, sessions are comparable. Report changes smaller than the noise as "no measurable change".

Checked:
- Only `step1_*` CSVs exist, so no stage has been measured and the old suites have no data to migrate.
- No git tags exist yet.
- `final.toml` has the same config hash as its last stage, so it stays out of the suite (it would only duplicate); it
  stays as the pointer for `-Stage final` profiling and convergence runs.
- `stage3a_nosync.toml` has a comment line containing `inherits = …`, so any parsing must skip comments.

## Changes

1. **Save this plan** to `docs/plan/2026-11-10-stages-suite-speedup.md`; add its CLAUDE.md plan-list line (supersedes
   the suite split in earlier plans).
2. **Suites**: new `configs/suites/stages.toml` with repeats 5, warm_cache, cooldown 80 °C / 60 s, in ladder order:
   - ResNet: baseline, 1a, 1b, 2a, 2b, 3a, 3b, 3c, 4a, 4b, 4c;
   - BERT: baseline, 2a, 3a, 3b, 3c, 4a, 4b, 4c, 5a, 5b.

   That's 21 configs × 5 = 105 runs, about 10 min per stage, or ~3.5–4 h all at once. A header comment explains the
   stage-by-stage use. Delete `step2_data.toml`, `step3_compute.toml` and `final.toml`. Keep `final_matrix.toml`.
3. **`hpc/bench.py`**: `--only SUBSTR [SUBSTR …]` keeps the configs whose path contains any of them (as in
   `tools.smoke_configs`). It prints what it kept; it combines with `--dry-run` and the done-skip. Docstring example →
   `stages`.
4. **`hpc/config.py`**: `ancestors(name)`. `"resnet50/stage1b_prefetch"` → `["resnet50/stage1a_workers",
   "resnet50/baseline"]`, read with `tomllib` (comments are ignored), following `inherits`. Missing files and
   compositions give `[]`.
5. **`analysis/tables.py`**:
   - `--suite` defaults to `stages`.
   - New columns: `previous` (nearest ancestor present in the suite) and `step ×` (median ÷ previous median), beside
     the existing speedup vs baseline.
   - New `--stage <model>/<stage>`: one line with samples/s (cv, runs), the previous stage and its samples/s (cv),
     step ×, × vs baseline, and BERT `useful_tokens_per_s`. It says "within run-to-run noise" when |step × − 1| <
     2·max(cv), and "not measured yet" if the stage has no rows.
   - The computation is split from the summary-file write, so `--stage` writes nothing.
6. **`analysis/plots.py`**:
   - `fig_waterfall`, `fig_variance`, `fig_stall_before_after` read `stages.csv` and the `stages` order.
   - The "after" bar of the before/after breakdown is `ancestors("<model>/final")[0]`, the last stage.
   - Figure file names unchanged.
7. **`tools/capture.ps1`** (PowerShell 5.1, ASCII; reads only Nsight CSVs plus the line from 5):
   - `Get-NsysSummary` also returns raw numbers.
   - `Get-StageChain` parses `^\s*inherits\s*=\s*"…"` (comments skipped by the anchor) up to the baseline.
   - `Get-BeforeAfter`: the `analysis.tables --stage` line, then a profile table against the nearest ancestor that
     has an nsys capture, or `-Against <stage>`. Columns: metric | previous | this | change (pp for shares, × for
     counts and ms).
   - `-Tool nsys` writes it as `## Before -> after` at the top of `notes.md`. New `-Tool compare -Stage X
     [-Against Y]` (no profiler); e.g. `-Stage final -Against baseline` for the overall view.
   - The cold-run `-Suite` defaults stay (`step1_cold`, `step2_cold`).
8. **Docs** (docs-sync):
   - **`docs/RUNBOOK.md`**:
     - §3 becomes "Stages suite, stage by stage". `tools.check_pipelines` first. Then per stage:
       `uv run python -m hpc.bench --suite stages --only <model>/<stage>` (~10 min) →
       `uv run python -m analysis.tables --stage <model>/<stage>` → profile per the guide → next stage. Or everything
       overnight without `--only`.
     - Drift check: the baseline against Step 1.
     - "Why ~1.8× not 2×" moves here.
     - §4 becomes the data × compute matrix (`final_matrix`).
     - §5: after-profiles, convergence (final, seeds 0/1), `analysis.tables --suite stages`, plots.
     - §7 scope switches edit `stages.toml`. §8 time budget. Tags: `v1-stages`, `v2-final`.
   - **Both guides**:
     - §2 per-stage loop starts with "time it" (`--only`), then "what did it buy" (`--stage`), then capture → read
       `Before -> after` in notes.md.
     - §3 lists `-Tool compare` / `-Against`.
     - §4 Step 2 becomes "check the speedup, then the numbers" (why speed only comes from the suite; the noise flag).
     - §6 gets a column "Suite should show (timing)": the direction expected per change. For ResNet:
       - 1a: samples/s up, data-wait down;
       - 1b: data-wait ~0;
       - 2a: CPU ms per image and h2d down;
       - 2b: warm ≈ same, cold much faster;
       - 3a: small gain;
       - 3b: fwd/bwd down;
       - 3c: the largest compute gain but well below 2× (only ~60 % of baseline GPU time is conv/GEMM);
       - 4a: fwd/bwd down;
       - 4b: step down, compile time up;
       - final: opt down.

       BERT likewise, plus 5a/5b: useful tokens/s up, padded fraction down.
     - ResNet §7b's warm comparison → `--suite stages`.
   - **README.md**: the suite and tables rows. **Skills**:
     - add-stage: add the stage to `stages.toml` in ladder order; `final` is no longer in a suite;
     - results-query: suite names, `--stage`, `previous` / `step ×`;
     - suite-composition: `stages`, `--only`;
     - profiling-capture: `compare`, `-Against`, the notes.md section;
     - quick-bench: `--only`.
   - **Docstrings**: `tools/query_results.py`.

## Verification

1. Config hashes of all stage configs unchanged (scratchpad hash dump before/after; only suites change).
2. `hpc.bench --suite stages --dry-run` → 105 runs. `--only resnet50/stage1a --dry-run` → 5 runs. `--only resnet50/`
   → 55 runs. `final_matrix --dry-run` unchanged (33).
3. `ancestors`: `resnet50/final` → 4c, 4b, …, baseline; `bert/stage5b_buckets` → 4c, …; removed step-1 names → `[]`.
4. `analysis.tables`, in a `uv run python -c` with the step-1 rows relabelled as `resnet50/baseline`, `stage1b_prefetch`
   (1a absent → previous = baseline), `stage2a_uint8_gpu` (previous = 1b): check `previous` / `step ×` by hand.
   `--stage resnet50/stage1a_workers` on the real files → "not measured yet". `--suite step1_baseline` unchanged
   apart from `previous` = "—".
5. Plots: `uv run python -m analysis.plots final` with no `stages.csv` → each figure skips by name. Then a scratchpad
   copy (relabelled `stages.csv` + `configs/suites/stages.toml`, with `RESULTS` pointed there) renders the waterfall,
   variance and before/after breakdown.
6. `capture.ps1`: parse check, ASCII check, `-DryRun`. `-Tool compare` on real data: copy the cold baseline capture's
   CSVs into a temporary `results\profiles\stage1a_workers\resnet50\nsys\test`, run `-Stage stage1a_workers -Tool
   compare` (chain 1a → baseline, sensible changes, "n/a" for files the old capture lacks), then delete the folder.
7. `tools.smoke_configs --only resnet50/baseline --skip-converge` still finds its configs (it scans suites for
   compositions); restore `smoke_summary.md` afterwards.
8. Docs: no references to the removed suites outside `docs/plan/` and `results/`; anchors resolve; commands match
   argparse / `param()`.
9. Commit only when asked.
