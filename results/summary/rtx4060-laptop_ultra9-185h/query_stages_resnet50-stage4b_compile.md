# stages: resnet50/stage4b_compile

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 11:45
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4b_compile --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                  config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage4b_compile       0         182.2        179.1        189.9     0.07863          349.9             True
resnet50/stage4b_compile       1         180.1        178.3        189.4     0.06226          353.9             True
resnet50/stage4b_compile       2         180.7        178.6        189.5     0.06388          352.6             True
resnet50/stage4b_compile       3         184.5        188.1        190.5     0.07999          345.3             True
resnet50/stage4b_compile       4         180.9        178.8        189.6     0.06398          352.4             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                          runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                
resnet50/stage4b_compile     5         181.7             180.1             184.5         0.009732        180.6        189.8     0.06975          350.8
```
