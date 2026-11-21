# stages: resnet50/stage1b

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 09:34
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage1b --cols samples_per_s step_ms_p50 step_ms_p95 cpu_pct_mean power_limit_mean_w sm_clock_median mem_clock_median preflight_failures run_id`

```
                   config  repeat  samples_per_s  step_ms_p50  step_ms_p95  cpu_pct_mean  power_limit_mean_w  sm_clock_median  mem_clock_median  preflight_failures                              run_id  plateau_reached
resnet50/stage1b_prefetch       0          117.8        543.2        545.2          11.1               49.81             1815              5471                 NaN stage1b_prefetch-r0-20261114-131229             True
resnet50/stage1b_prefetch       2            118        542.7        544.8         11.08               49.85             1800              5471                 NaN stage1b_prefetch-r2-20261114-131904             True
resnet50/stage1b_prefetch       3          117.8        543.6        545.6         11.24               49.77             1770              5471                 NaN stage1b_prefetch-r3-20261114-132130             True
resnet50/stage1b_prefetch       1          118.1          542        545.7         14.01                49.3             1815              5471                 NaN stage1b_prefetch-r1-20261121-092815             True
resnet50/stage1b_prefetch       4          117.9        542.4        546.4         13.88               49.32             1815              5471                 NaN stage1b_prefetch-r4-20261121-093046             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                           runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  step_ms_p95  cpu_pct_mean  power_limit_mean_w  sm_clock_median  mem_clock_median  preflight_failures
config                                                                                                                                                                                                                   
resnet50/stage1b_prefetch     5          117.9              117.8              118.1         0.0009702        542.8        545.5         12.26               49.61             1803              5471                 NaN
```
