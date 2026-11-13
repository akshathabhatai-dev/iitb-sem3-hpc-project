# baseline · resnet50 · cold · 2026-11-13 20:19

Cold-cache BENCHMARK (timing, not a profile). The data is in `results/raw/step1_cold.csv`; this file only points to it.

- commit: 1edb82d (with uncommitted changes)
- pre-flight: passed (hpc.train refuses to run a benchmark otherwise)
- status: complete (3 repeats)
- command: `tools\capture.bat -Model resnet50 -Stage baseline -Tool cold`
- before each repeat: `E:\softwares\hpc\RAMMap\RAMMap.exe -AcceptEula -Et` (Empty Standby List), 5 s pause, then `hpc.train --mode bench --set run.cache_state=cold`
- suite: `step1_cold` -> `results/raw/step1_cold.csv`

## Runs (`results/raw/runs/<run_id>/`)

- `baseline-r0-20261113-201101`
- `baseline-r1-20261113-201400`
- `baseline-r2-20261113-201637`

## Table (`analysis.tables --suite step1_cold`, all rows in the suite)

| config | runs | samples/s | step p50 ms | step p95 ms | data-wait | GPU span | TFLOPS | % peak | CPU ms/sample | VRAM MiB | SM MHz | max C | throttled | run_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50/baseline | 9 | 70.8 | 903 | 968 | 40% | 60% | 1.72 | 19 | 143.0 | 6776 | 1860 | 72 | 65% | 10.0% |

## Summary (all `baseline` rows in `step1_cold`, including earlier runs)

`uv run python -m tools.query_results --suite step1_cold --config resnet50/baseline`

```

mean per config (samples_per_s: also min / max / cv across repeats)
                   runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean
config                                                                                                                                                                                                                                
resnet50/baseline     9          68.23              51.57              73.58           0.09998          925          0.4255         0.5742            1.657             1905         36.86                  50        73         52.08
```

