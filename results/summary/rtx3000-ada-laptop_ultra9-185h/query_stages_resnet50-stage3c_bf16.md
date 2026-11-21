# stages: resnet50/stage3c_bf16

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 18:05
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3c_bf16 --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
               config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage3c_bf16       0         186.8        185.8        193.3     0.05255          341.5             True
resnet50/stage3c_bf16       1         187.9          187        193.7     0.05342          339.5             True
resnet50/stage3c_bf16       2           189        188.9        202.6     0.05913          337.6             True
resnet50/stage3c_bf16       3         189.7        189.4        202.4     0.05855          336.4             True
resnet50/stage3c_bf16       4         188.2        188.5          198     0.07575          338.9             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                       runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                             
resnet50/stage3c_bf16     5         188.3             186.8             189.7         0.005825        187.9          198     0.05988          338.8
```
