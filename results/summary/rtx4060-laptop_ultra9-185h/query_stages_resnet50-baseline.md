# stages: resnet50/baseline

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-14 21:25
- command: `uv run python -m tools.query_results --suite stages --config resnet50/baseline --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
           config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/baseline       0         952.3        970.3         1032     0.05806          67.26             True
resnet50/baseline       1         991.3        981.2         1088     0.05854          64.58             True
resnet50/baseline       2          1032         1033         1110     0.04854          62.01             True
resnet50/baseline       3          1029         1011         1119     0.07625          62.28             True
resnet50/baseline       4          1003         1002         1055     0.03765           63.8             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                   runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                         
resnet50/baseline     5          1001             952.3              1032          0.03236        999.6         1081     0.05581          63.99
```
