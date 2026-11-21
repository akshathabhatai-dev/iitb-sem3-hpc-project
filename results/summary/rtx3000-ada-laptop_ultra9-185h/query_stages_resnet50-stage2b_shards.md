# stages: resnet50/stage2b_shards

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 12:57
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage2b_shards --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                 config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage2b_shards       0         543.2        543.1        545.2    0.002376          117.8             True
resnet50/stage2b_shards       1         544.8        544.4          549    0.004254          117.5             True
resnet50/stage2b_shards       2           545        544.6        548.7    0.004407          117.4             True
resnet50/stage2b_shards       3         544.5        544.7          546    0.002145          117.5             True
resnet50/stage2b_shards       4         545.2          545        546.9     0.00268          117.4             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                         runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                               
resnet50/stage2b_shards     5         544.5             543.2             545.2         0.001472        544.4        547.1    0.003172          117.5
```
