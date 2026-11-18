---
name: results-query
description: Use for ANY question about measured results in this repo - throughput / samples/s / tokens/s, speedup, step time, data-wait, per-phase times, GPU clock, power, temperature, repeat spread or CV, "how fast was stage X", "compare A vs B", "did suite Y finish", "which runs are invalid". Covers results/raw/<machine>/*.csv (suite CSVs stages, final_matrix, step1_*, *_cold, calibrate, adhoc; also machine_*, max_batch, padding, converge), results/summary/<machine>/, profile notes.md. Use tools/query_results.py; never Read the CSVs.
---

# Querying results

Suite CSVs have 110+ columns per row. Never `Read`, `Grep` or `Get-Content` `results/raw/<machine>/*.csv`; always:

```powershell
uv run python -m tools.query_results --list                                   # CSVs + row counts
uv run python -m tools.query_results --suite stages                           # per-run rows + per-config summary
uv run python -m tools.query_results --suite stages --config resnet50/ --summary
uv run python -m tools.query_results --suite stages --config bert/stage5 --cols useful_tokens_per_s padded_token_frac step_ms_p50
uv run python -m tools.query_results --suite stages --list-cols _ms_           # find column names (substring)
uv run python -m tools.query_results --machine <id> --suite stages --summary  # another machine's results
```

- Results are per machine (`uv run python -m hpc.machine --describe`: this machine's id and the others in the repo).
  `query_results` and `analysis.tables` read this machine's folder by default; pass `--machine <id>` for another
  one. Never mix two machines' numbers in one comparison.

- Config names are `config_file` without `configs/` and `.toml`: `resnet50/baseline`,
  `resnet50/stage1b_prefetch + resnet50/stage4c_fused_opt[compute]`. `--config` is a substring filter
  (several = OR). Use the model folder (`resnet50/`, `bert/`): step-1 names repeat across models.
- The first column also gets min / max / cv across repeats, so put the metric being asked about first.
- `stages_1b_waitstream`: the 5 ResNet 1b rows of 2026-11-10, timed while its copy never overlapped compute (prefetcher
  wait order + `StepTimer` events; docs/plan/2026-11-14-stream-prefetcher-wait-order.md). Before-fix evidence, never 1b.
- Copy/compute overlap check: `step_ms_p50` − `gpu_step_ms_p50` (~1 ms when hidden, ~6–7 ms when the 1b copy is
  serialised) and `gpu_span_frac`.
- Defaults: samples_per_s, step_ms_p50, data_wait_frac, gpu_span_frac, achieved_tflops, sm_clock_median,
  power_mean_w, power_limit_mean_w, temp_max, cpu_pct_mean (+ useful_tokens_per_s, padded_token_frac when present).
- Other columns worth knowing (check with `--list-cols` first; old CSVs lack newer ones): `h2d_ms_mean`
  `fwd_ms_mean` `bwd_ms_mean` `opt_ms_mean`, `gpu_step_ms_p50`, `step_ms_p95`, `first_step_s`, `warmup_s`,
  `plateau_reached`, `recompiles_in_window`, `dynamo_unique_graphs`, `peak_mem_reserved_mib`, `pct_of_measured_peak`,
  `cpu_core_s_per_sample`, `tokens_per_s`, `distinct_seq_lens`, `throttled_frac`, `git_sha`, `git_dirty`, and every
  config setting flattened (`data.num_workers`, `compute.precision`, ...).

## Validity

- The script warns about rows with non-empty `preflight_failures` (made with `--force`): not data.
- A run far slower than its repeats with low `power_limit_mean_w` or high `cpu_pct_mean` was contaminated by other
  load (RUNBOOK section 9): the fix is deleting the row and re-running the suite (it resumes). Ask before deleting rows.
- Target spread: cv <= ~3 % (RUNBOOK section 3).
- Speeds come only from these CSVs, never from a profiled run.

## Other sources

- Every `query_results --suite` call also writes `results/summary/<machine>/query_<suite>[_<config>].md`
  (overwritten by the next query with the same suite and `--config`).
- Official speedup table (medians; also writes `results/summary/<machine>/<suite>.md` and `<suite>.csv`): `uv run python -m analysis.tables`
  (suite `stages` by default; `--suite final_matrix` for the matrix). Columns `previous` + `step x` = this stage over
  the nearest stage it inherits that is in the suite (what one change bought), `vs baseline` = over its model's
  baseline (`--baseline` overrides), `run_cv`.
- "What did stage X buy?": `uv run python -m analysis.tables --stage resnet50/stage1a_workers` (ASCII; also writes
  `results/summary/<machine>/<suite>_<model>_<stage>.md`;
  flags a step within twice the larger CV as noise; `final` maps to its identical last stage by config hash).
- Figures for a stage's analysis PDF: `uv run python -m analysis.stage_figures resnet50/stage3a_nosync` (numbers from
  `analysis.tables.compute`; writes `results/figures/<machine>/stages_<model>_<stage>/`, incl. `figures.md` with the
  numbers behind each figure; 16-20: latency, latency/throughput vs batch from `max_batch.csv`, GPU energy and
  cost per epoch (`--price-per-hour`), Amdahl per change from phase times, Amdahl fit of `cpu_threads.csv`). The worker-count choice (same for every stage) is `uv run python -m analysis.plots data` -> `results/figures/<machine>/data_worker_choice.png` + `.md`.
- Stages timed one at a time (`hpc.bench --only`) are not interleaved with their parent: the drift check is the
  baseline vs Step 1 (`--suite step1_replay --config resnet50/r0_naive`, ~80 img/s), RUNBOOK section 3.
- Per-step / telemetry traces `results/raw/<machine>/runs/<run_id>/` are Read-denied. If truly needed, aggregate them in a
  one-off `uv run python -c "..."` with pandas and print only the numbers.
- Profile facts (shares, counts, top kernels): `results/profiles/<machine>/<stage>/<model>/<tool>/<stamp>/notes.md`; or
  `tools\capture.bat -Tool summary -Path <capture folder>`. Do not read the `nsys_*.csv` / `ncu_details_*.csv` exports.
- Measured peaks: `results/machine/<machine>/ceilings.json`. Narrative findings: `results/notes/*.md`.
