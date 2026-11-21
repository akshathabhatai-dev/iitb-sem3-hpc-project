# stages: resnet50/stage4c_fused_opt

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 12:26
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4c_fused_opt --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                    config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage4c_fused_opt       0         178.2          175        190.5     0.06771          357.6             True
resnet50/stage4c_fused_opt       1         177.8        174.8        190.7     0.06765          358.6             True
resnet50/stage4c_fused_opt       2         177.7        174.8        190.3     0.07591          358.8             True
resnet50/stage4c_fused_opt       3         178.1        175.1        190.3     0.06803            358             True
resnet50/stage4c_fused_opt       4         178.6        175.1        190.5     0.06782          356.9             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                            runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                  
resnet50/stage4c_fused_opt     5         178.1             177.7             178.6         0.002123        174.9        190.5     0.06943            358
```
