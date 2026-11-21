# stages: resnet50/stage3a_nosync

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 13:20
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3a_nosync --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                 config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage3a_nosync       0           438        441.5        448.8     0.09249          144.5             True
resnet50/stage3a_nosync       1         445.5        446.4        504.6      0.1011          142.1             True
resnet50/stage3a_nosync       2           482        509.9        519.3      0.1154          131.4             True
resnet50/stage3a_nosync       3         456.4        449.2        511.5      0.1084          138.7             True
resnet50/stage3a_nosync       4         443.2        448.7          451     0.09322          142.9             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                         runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                               
resnet50/stage3a_nosync     5           453               438               482          0.03874        459.2          487      0.1021          139.9
```
