# stages: resnet50/stage3c_bf16

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-18 14:16
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3c_bf16 --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
               config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage3c_bf16       0         231.8        235.2          241     0.06206          274.9             True
resnet50/stage3c_bf16       1         231.7        235.8        238.5     0.06153          275.1             True
resnet50/stage3c_bf16       2         232.2        236.4        239.2      0.0639          274.5             True
resnet50/stage3c_bf16       3         232.5        236.5        239.9     0.06259          274.1             True
resnet50/stage3c_bf16       4         231.5        236.2        239.6     0.06484          275.3             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                       runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                             
resnet50/stage3c_bf16     5           232             231.5             232.5         0.001794          236        239.6     0.06298          274.8
```
