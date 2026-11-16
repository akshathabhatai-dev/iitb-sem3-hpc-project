# step2_cold: resnet50/stage2a_uint8_gpu

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 16:31
- command: `uv run python -m tools.query_results --suite step2_cold --config resnet50/stage2a_uint8_gpu --summary`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean
config                                                                                                                                                                                                                                         
resnet50/stage2a_uint8_gpu     3          117.8              117.5              117.9          0.002132        543.5        0.001292         0.9984             2.86             1680         49.76                  50     74.33         17.27
```
