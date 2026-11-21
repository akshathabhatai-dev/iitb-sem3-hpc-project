# stages: resnet50/stage4c_fused_opt

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-17 05:59
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4c_fused_opt --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                    config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage4c_fused_opt       0         146.6        143.9        153.5     0.05921          435.3             True
resnet50/stage4c_fused_opt       1         146.6        143.9        153.8      0.0586            435             True
resnet50/stage4c_fused_opt       2         146.9        144.2        153.6     0.05831          434.2             True
resnet50/stage4c_fused_opt       3         146.9          144        153.7     0.05816          434.2             True
resnet50/stage4c_fused_opt       4         146.8        144.6        153.5     0.05859          434.6             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                            runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                  
resnet50/stage4c_fused_opt     5         146.8             146.6             146.9         0.001073        144.1        153.6     0.05858          434.6
```
