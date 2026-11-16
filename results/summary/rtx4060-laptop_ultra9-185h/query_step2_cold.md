# step2_cold

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 16:33
- command: `uv run python -m tools.query_results --suite step2_cold --cols samples_per_s step_ms_p50 step_ms_p95 data_wait_frac cpu_core_s_per_sample timestamp`

```
                    config  repeat  samples_per_s  step_ms_p50  step_ms_p95  data_wait_frac  cpu_core_s_per_sample           timestamp  plateau_reached
   resnet50/stage2b_shards       0          117.3        545.7        550.5        0.001297                0.01011 2026-11-15T20:20:20             True
   resnet50/stage2b_shards       1          117.5        544.7        547.5        0.002882                0.01281 2026-11-15T20:22:39             True
   resnet50/stage2b_shards       2          117.3        545.3        549.1        0.002727                0.01196 2026-11-15T20:25:16             True
resnet50/stage2a_uint8_gpu       0          117.8        543.1        545.6        0.001325                0.01136 2026-11-16T16:23:11             True
resnet50/stage2a_uint8_gpu       1          117.5        544.8        547.4        0.001291                0.01098 2026-11-16T16:26:01             True
resnet50/stage2a_uint8_gpu       2          117.9        542.6        545.4        0.001261                0.01082 2026-11-16T16:28:48             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  step_ms_p95  data_wait_frac  cpu_core_s_per_sample
config                                                                                                                                                                  
resnet50/stage2b_shards        3          117.4              117.3              117.5         0.0009187        545.3          549        0.002302                0.01163
resnet50/stage2a_uint8_gpu     3          117.8              117.5              117.9          0.002132        543.5        546.1        0.001292                0.01105
```
