# stages: resnet50/stage2b, resnet50/stage3a

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 16:53
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage2b resnet50/stage3a --cols samples_per_s gpu_step_ms_p50 fwd_ms_mean bwd_ms_mean opt_ms_mean h2d_ms_mean sm_clock_median power_mean_w cpu_pct_mean`

```
                 config  repeat  samples_per_s  gpu_step_ms_p50  fwd_ms_mean  bwd_ms_mean  opt_ms_mean  h2d_ms_mean  sm_clock_median  power_mean_w  cpu_pct_mean  plateau_reached
resnet50/stage2b_shards       0          117.8            542.3        169.9        363.3          8.3      0.02897             1800         47.96         9.108             True
resnet50/stage2b_shards       1          117.5            543.6        170.1        364.8          8.3      0.03745             1785         48.23         10.78             True
resnet50/stage2b_shards       2          117.4            543.7        170.1        364.9        8.303      0.03024             1770         47.92         9.919             True
resnet50/stage2b_shards       3          117.5            543.8        170.1        364.4        8.305      0.02911             1770         49.01         8.799             True
resnet50/stage2b_shards       4          117.4            544.1        170.2        364.9        8.309      0.02935             1770         48.54         11.93             True
resnet50/stage3a_nosync       0          144.5            442.8        142.7        293.5        6.477     0.004492             1590         49.81         4.112             True
resnet50/stage3a_nosync       1          142.1            444.5        146.8        296.9        6.625     0.003876             1605         49.46         5.324             True
resnet50/stage3a_nosync       2          131.4            511.2        161.3        318.2        7.546     0.004465             1755         48.88         4.107             True
resnet50/stage3a_nosync       3          138.7            448.6        151.2        303.2        6.852     0.004181             1635         49.32         4.256             True
resnet50/stage3a_nosync       4          142.9              448        146.1        295.3        6.485     0.004171             1545         49.65         4.295             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                         runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  gpu_step_ms_p50  fwd_ms_mean  bwd_ms_mean  opt_ms_mean  h2d_ms_mean  sm_clock_median  power_mean_w  cpu_pct_mean
config                                                                                                                                                                                                                
resnet50/stage2b_shards     5          117.5              117.4              117.8          0.001459            543.5        170.1        364.5        8.303      0.03102             1779         48.33         10.11
resnet50/stage3a_nosync     5          139.9              131.4              144.5           0.03729              459        149.6        301.4        6.797     0.004237             1626         49.42         4.419
```
