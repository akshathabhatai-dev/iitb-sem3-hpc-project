# stages: resnet50/stage2a_uint8_gpu

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 12:34
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage2a_uint8_gpu --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                    config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage2a_uint8_gpu       0         543.1        542.6          546    0.004874          117.8             True
resnet50/stage2a_uint8_gpu       1         547.6          544        575.4     0.02051          116.9             True
resnet50/stage2a_uint8_gpu       2         544.1        543.7        546.8    0.004848          117.6             True
resnet50/stage2a_uint8_gpu       3         544.1        543.9          546     0.00282          117.6             True
resnet50/stage2a_uint8_gpu       4           544        543.7        547.7    0.004838          117.7             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                            runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                  
resnet50/stage2a_uint8_gpu     5         544.6             543.1             547.6         0.003227        543.6        552.4    0.007579          117.5
```
