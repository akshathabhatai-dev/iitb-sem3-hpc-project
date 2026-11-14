# stages: resnet50/stage1b_prefetch

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-14 21:28
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage1b_prefetch --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                   config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage1b_prefetch       0         549.7        549.6        552.6     0.00488          116.4             True
resnet50/stage1b_prefetch       1         551.7        544.3        550.5     0.09601            116             True
resnet50/stage1b_prefetch       2         546.9        546.6        550.7    0.004359            117             True
resnet50/stage1b_prefetch       3         545.2        544.8        548.6     0.00364          117.4             True
resnet50/stage1b_prefetch       4         542.5        542.5        544.9    0.003423            118             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                           runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                 
resnet50/stage1b_prefetch     5         547.2             542.5             551.7          0.00666        545.6        549.5     0.02246            117
```
