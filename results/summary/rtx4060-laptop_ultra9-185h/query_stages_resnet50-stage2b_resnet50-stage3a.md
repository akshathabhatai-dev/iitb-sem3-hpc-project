# stages: resnet50/stage2b, resnet50/stage3a

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 21:58
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage2b resnet50/stage3a --cols achieved_tflops flops_per_step samples_per_s pct_of_measured_peak`

```
                 config  repeat  achieved_tflops  flops_per_step  samples_per_s  pct_of_measured_peak  plateau_reached
resnet50/stage2b_shards       0            2.858       1.554e+12          117.7                 48.65             True
resnet50/stage2b_shards       1             2.86       1.554e+12          117.7                 48.67             True
resnet50/stage2b_shards       2            2.863       1.554e+12          117.9                 48.73             True
resnet50/stage2b_shards       3            2.862       1.554e+12          117.8                 48.71             True
resnet50/stage2b_shards       4            2.863       1.554e+12          117.9                 48.73             True
resnet50/stage3a_nosync       0            3.123       1.554e+12          128.6                 53.16             True
resnet50/stage3a_nosync       1            3.162       1.554e+12          130.2                 53.82             True
resnet50/stage3a_nosync       2            3.167       1.554e+12          130.4                 53.91             True
resnet50/stage3a_nosync       3            3.145       1.554e+12          129.5                 53.53             True
resnet50/stage3a_nosync       4            3.151       1.554e+12          129.7                 53.63             True
```

```
mean per config (achieved_tflops: also min / max / cv across repeats)
                         runs  achieved_tflops  achieved_tflops_min  achieved_tflops_max  achieved_tflops_cv  flops_per_step  samples_per_s  pct_of_measured_peak
config                                                                                                                                                           
resnet50/stage2b_shards     5            2.861                2.858                2.863           0.0007736       1.554e+12          117.8                  48.7
resnet50/stage3a_nosync     5             3.15                3.123                3.167            0.005465       1.554e+12          129.7                 53.61
```
