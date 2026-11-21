# stages: resnet50/stage4a_channels_last

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 18:57
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4a_channels_last --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                        config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage4a_channels_last       0         154.3        153.4        162.9      0.0511          413.6             True
resnet50/stage4a_channels_last       1         155.3        153.6        163.4     0.05207          410.9             True
resnet50/stage4a_channels_last       2         154.3        153.4        162.8     0.05008          413.4             True
resnet50/stage4a_channels_last       3         154.9        153.5        163.2     0.05172          412.1             True
resnet50/stage4a_channels_last       4         154.2        153.4        162.9     0.05065          413.7             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                                runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                      
resnet50/stage4a_channels_last     5         154.6             154.2             155.3         0.002984        153.4          163     0.05112          412.7
```
