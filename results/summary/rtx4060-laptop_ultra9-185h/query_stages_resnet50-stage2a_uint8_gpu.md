# stages: resnet50/stage2a_uint8_gpu

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 15:05
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage2a_uint8_gpu --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                    config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage2a_uint8_gpu       0         545.4        545.5        548.7    0.004043          117.3             True
resnet50/stage2a_uint8_gpu       1         543.4        543.4        545.7    0.002949          117.8             True
resnet50/stage2a_uint8_gpu       2         542.8          543        545.3      0.0034          117.9             True
resnet50/stage2a_uint8_gpu       3         543.2        543.5        545.7    0.003618          117.8             True
resnet50/stage2a_uint8_gpu       4         544.1        543.9          547    0.006113          117.6             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                            runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                  
resnet50/stage2a_uint8_gpu     5         543.8             542.8             545.4         0.001907        543.9        546.5    0.004025          117.7
```
