# stages: resnet50/stage3

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 18:27
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3 --cols samples_per_s mem_clock_median sm_clock_median fwd_ms_mean bwd_ms_mean opt_ms_mean cpu_pct_mean --summary`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                         runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  mem_clock_median  sm_clock_median  fwd_ms_mean  bwd_ms_mean  opt_ms_mean  cpu_pct_mean
config                                                                                                                                                                                      
resnet50/stage3a_nosync     5          139.9              131.4              144.5           0.03729              6695             1626        149.6        301.4        6.797         4.419
resnet50/stage3b_tf32       5          181.2              178.7              188.2           0.02235              7801             1479          119        228.3        5.964         5.264
resnet50/stage3c_bf16       5          338.8              336.4              341.5          0.005742              7801             1551           67        115.6        6.231         8.661
```
