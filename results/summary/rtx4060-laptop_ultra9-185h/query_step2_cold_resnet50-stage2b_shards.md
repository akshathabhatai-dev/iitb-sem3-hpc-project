# step2_cold: resnet50/stage2b_shards

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 20:27
- command: `uv run python -m tools.query_results --suite step2_cold --config resnet50/stage2b_shards --summary`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                         runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean
config                                                                                                                                                                                                                                      
resnet50/stage2b_shards     3          117.4              117.3              117.5         0.0009187        545.3        0.002302         0.9972            2.851             1670         49.76                  50        76         27.04
```
