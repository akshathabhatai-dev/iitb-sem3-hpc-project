# stage2a_uint8_gpu · resnet50 · cold · 2026-11-16 16:31

Cold-cache BENCHMARK (timing, not a profile). The data is in `results/raw/rtx4060-laptop_ultra9-185h/step2_cold.csv`; this file only points to it.

- machine: rtx4060-laptop_ultra9-185h
- commit: 031dd21 (with uncommitted changes)
- pre-flight: passed (hpc.train refuses to run a benchmark otherwise)
- status: complete (3 repeats)
- command: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool cold`
- before each repeat: `E:\softwares\hpc\RAMMap\RAMMap.exe -AcceptEula -Et` (Empty Standby List), 5 s pause, then `hpc.train --mode bench --set run.cache_state=cold`
- suite: `step2_cold` -> `results/raw/rtx4060-laptop_ultra9-185h/step2_cold.csv`

## Runs (`results/raw/rtx4060-laptop_ultra9-185h/runs/<run_id>/`)

- `stage2a_uint8_gpu-r0-20261116-162316`
- `stage2a_uint8_gpu-r1-20261116-162607`
- `stage2a_uint8_gpu-r2-20261116-162853`

## Table (`analysis.tables --suite step2_cold`, all rows in the suite)

| config | runs | samples/s | step p50 ms | step p95 ms | data-wait | GPU span | TFLOPS | % peak | CPU ms/sample | VRAM MiB | SM MHz | max C | throttled | previous | step x | run_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50/stage2b_shards | 3 | 117.3 | 545 | 549 | 0% | 100% | 2.85 | 49 | 12.0 | 6874 | 1680 | 75 | 100% | stage2a_uint8_gpu | 1.00x | 0.1% |
| resnet50/stage2a_uint8_gpu | 3 | 117.8 | 543 | 546 | 0% | 100% | 2.86 | 49 | 11.0 | 6874 | 1680 | 74 | 100% | ù | ù | 0.2% |

## Summary (all `stage2a_uint8_gpu` rows in `step2_cold`, including earlier runs)

`uv run python -m tools.query_results --suite step2_cold --config resnet50/stage2a_uint8_gpu`

```

mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean
config                                                                                                                                                                                                                                         
resnet50/stage2a_uint8_gpu     3          117.8              117.5              117.9          0.002132        543.5        0.001292         0.9984             2.86             1680         49.76                  50     74.33         17.27
```

