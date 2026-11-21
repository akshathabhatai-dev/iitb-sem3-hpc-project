# stages: resnet50/stage3b_tf32

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 17:42
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3b_tf32 --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
               config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage3b_tf32       0           337        337.5        357.1     0.08427          188.2             True
resnet50/stage3b_tf32       1         355.2        356.4        416.1      0.1108          178.7             True
resnet50/stage3b_tf32       2         350.1        348.6        378.9     0.09497          181.3             True
resnet50/stage3b_tf32       3         354.7        350.1        404.1      0.1073          178.9             True
resnet50/stage3b_tf32       4         354.7        349.9        414.2      0.1137            179             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                       runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                             
resnet50/stage3b_tf32     5         350.3               337             355.2          0.02215        348.5        394.1      0.1022          181.2
```
