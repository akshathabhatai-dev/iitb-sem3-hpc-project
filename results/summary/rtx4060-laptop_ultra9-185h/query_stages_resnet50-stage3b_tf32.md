# stages: resnet50/stage3b_tf32

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-17 21:02
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3b_tf32 --cols step_ms_mean step_ms_p50 step_ms_p95 step_ms_cv samples_per_s`

```
               config  repeat  step_ms_mean  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s  plateau_reached
resnet50/stage3b_tf32       0         400.4        403.1        416.3      0.0898          158.3             True
resnet50/stage3b_tf32       1         404.3        410.1        419.2     0.09115          156.7             True
resnet50/stage3b_tf32       2         403.4        409.4        418.3     0.09274            157             True
resnet50/stage3b_tf32       3         401.3        406.4        415.1     0.09076          157.8             True
resnet50/stage3b_tf32       4         403.6        408.4        418.8       0.091            157             True
```

```
mean per config (step_ms_mean: also min / max / cv across repeats)
                       runs  step_ms_mean  step_ms_mean_min  step_ms_mean_max  step_ms_mean_cv  step_ms_p50  step_ms_p95  step_ms_cv  samples_per_s
config                                                                                                                                             
resnet50/stage3b_tf32     5         402.6             400.4             404.3         0.004089        407.5        417.5     0.09109          157.4
```
