# stages: resnet50/stage4a_channels_last

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 00:04
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4a_channels_last --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                        config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage4a_channels_last       0         195.4          194        205.2     0.06155          326.3             True
resnet50/stage4a_channels_last       1         194.1        194.5        204.5     0.05611          328.4             True
resnet50/stage4a_channels_last       2         197.7        203.6        205.6     0.06236          322.6             True
resnet50/stage4a_channels_last       3           194        190.9        204.6     0.06075          328.7             True
resnet50/stage4a_channels_last       4         193.5        190.3        205.3     0.06135          329.6             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                                runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                      
resnet50/stage4a_channels_last     5         194.9             193.5             197.7         0.008613        194.7          205     0.06042          327.1
```
