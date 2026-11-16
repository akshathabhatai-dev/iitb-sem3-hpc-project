# stages: resnet50/stage3a_nosync

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 17:13
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3a_nosync --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                 config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage3a_nosync       0         491.6        499.4        504.4     0.09893          128.6             True
resnet50/stage3a_nosync       1         485.7        490.2        500.4     0.09827          130.2             True
resnet50/stage3a_nosync       2         484.9        489.2        500.8     0.09927          130.4             True
resnet50/stage3a_nosync       3         488.3        494.8        501.6     0.09858          129.5             True
resnet50/stage3a_nosync       4         487.4        492.9        502.2     0.09875          129.7             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                         runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                               
resnet50/stage3a_nosync     5         487.6             484.9             491.6         0.005398        493.3        501.9     0.09876          129.7
```
