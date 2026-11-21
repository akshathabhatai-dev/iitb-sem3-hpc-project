# stages: resnet50/stage4b_compile

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-17 05:46
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4b_compile --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                  config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage4b_compile       0         147.6        150.8          154     0.06051          432.2             True
resnet50/stage4b_compile       1         149.1        152.3        154.1     0.05833          427.7             True
resnet50/stage4b_compile       2         148.8        152.2        154.1     0.05948          428.7             True
resnet50/stage4b_compile       3           149        152.2          154     0.05962          428.2             True
resnet50/stage4b_compile       4         151.5        152.8        156.4     0.05707          421.1             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                          runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                
resnet50/stage4b_compile     5         149.2             147.6             151.5         0.009592        152.1        154.5       0.059          427.6
```
