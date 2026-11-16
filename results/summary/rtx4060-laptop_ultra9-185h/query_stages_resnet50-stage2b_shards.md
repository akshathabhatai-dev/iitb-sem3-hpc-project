# stages: resnet50/stage2b_shards

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 20:13
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage2b_shards --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                 config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage2b_shards       0         543.8        543.8        547.1    0.003808          117.7             True
resnet50/stage2b_shards       1         543.5        543.9        545.6    0.002931          117.7             True
resnet50/stage2b_shards       2         542.9          543        544.8    0.002837          117.9             True
resnet50/stage2b_shards       3         543.1          543        545.7    0.003669          117.8             True
resnet50/stage2b_shards       4         542.9          543        545.3    0.003092          117.9             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                         runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                               
resnet50/stage2b_shards     5         543.3             542.9             543.8         0.000763        543.3        545.7    0.003268          117.8
```
