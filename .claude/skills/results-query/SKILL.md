---
name: results-query
description: Use for ANY question about measured results in this repo - throughput / samples/s / tokens/s, speedup, step time, data-wait, per-phase times, GPU clock, power, temperature, repeat spread or CV, "how fast was stage X", "compare A vs B", "did suite Y finish", "which runs are invalid". Covers results/raw/*.csv (suite CSVs step1_*, step2_data, step3_compute, final, final_matrix, *_cold, calibrate, adhoc; also machine_*, max_batch, padding, converge), results/summary/, profile notes.md. Use tools/query_results.py; never Read the CSVs.
---

# Querying results

Suite CSVs have 110+ columns per row. Never `Read`, `Grep` or `Get-Content` `results/raw/*.csv`; always:

```powershell
uv run python -m tools.query_results --list                                   # CSVs + row counts
uv run python -m tools.query_results --suite step2_data                       # per-run rows + per-config summary
uv run python -m tools.query_results --suite final --config resnet50/ --summary
uv run python -m tools.query_results --suite step3_compute --config bert/stage5 --cols useful_tokens_per_s padded_token_frac step_ms_p50
uv run python -m tools.query_results --suite step2_data --list-cols _ms_       # find column names (substring)
```

- Config names are `config_file` without `configs/` and `.toml`: `resnet50/baseline`,
  `resnet50/stage1b_prefetch + resnet50/stage4c_fused_opt[compute]`. `--config` is a substring filter
  (several = OR). Use the model folder (`resnet50/`, `bert/`): step-1 names repeat across models.
- The first column also gets min / max / cv across repeats, so put the metric being asked about first.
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

- Official speedup table (medians; also writes `results/summary/<suite>.csv`):
  `uv run python -m analysis.tables --suite <suite> --baseline resnet50/baseline bert/baseline`
  (step3_compute uses `--baseline resnet50/stage2b_shards bert/stage2a_pretokenized`).
- Per-step / telemetry traces `results/raw/runs/<run_id>/` are Read-denied. If truly needed, aggregate them in a
  one-off `uv run python -c "..."` with pandas and print only the numbers.
- Profile facts (shares, counts, top kernels): `results/profiles/<stage>/<model>/<tool>/<stamp>/notes.md`; or
  `tools\capture.bat -Tool summary -Path <capture folder>`. Do not read the `nsys_*.csv` / `ncu_details_*.csv` exports.
- Measured peaks: `results/machine/ceilings.json`. Narrative findings: `results/notes/*.md`.
