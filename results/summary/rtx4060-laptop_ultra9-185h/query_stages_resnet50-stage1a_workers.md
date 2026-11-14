# stages: resnet50/stage1a_workers

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-14 21:17
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage1a_workers --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
                  config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage1a_workers       0         710.3        716.4          781     0.07317          90.11             True
resnet50/stage1a_workers       1         665.3        665.1        685.3     0.01906          96.19             True
resnet50/stage1a_workers       2         645.9        645.1        676.6     0.03043          99.08             True
resnet50/stage1a_workers       3         615.9        621.8        645.1     0.03711          103.9             True
resnet50/stage1a_workers       4         586.8        588.7        615.7     0.03437            109             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                          runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                                
resnet50/stage1a_workers     5         644.8             586.8             710.3          0.07317        647.4        680.7     0.03883          99.65
```
