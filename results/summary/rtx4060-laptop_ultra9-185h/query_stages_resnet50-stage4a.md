# stages: resnet50/stage4a

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 10:48
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4a --cols samples_per_s sm_clock_median power_limit_mean_w cpu_pct_mean temp_max`

```
                        config  repeat  samples_per_s  sm_clock_median  power_limit_mean_w  cpu_pct_mean  temp_max  plateau_reached
resnet50/stage4a_channels_last       0          326.3             1725                  50         10.94        75             True
resnet50/stage4a_channels_last       1          328.4             1740                  50         20.14        74             True
resnet50/stage4a_channels_last       2          322.6             1740                  50          6.75        73             True
resnet50/stage4a_channels_last       3          328.7             1740                  50          6.81        73             True
resnet50/stage4a_channels_last       4          329.6             1755                  50          7.26        73             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                                runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  sm_clock_median  power_limit_mean_w  cpu_pct_mean  temp_max
config                                                                                                                                                                  
resnet50/stage4a_channels_last     5          327.1              322.6              329.6          0.008575             1740                  50         10.38      73.6
```
