# stages: resnet50/baseline, resnet50/stage1b, resnet50/stage3b, resnet50/stage4c

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-21 14:34
- command: `uv run python -m tools.query_results --machine rtx4060-laptop_ultra9-185h --suite stages --config resnet50/baseline resnet50/stage1b resnet50/stage3b resnet50/stage4c --cols power_limit_mean_w power_limit_min_w power_limit_max_w pre_power_limit_w throttled_frac power_capped_frac sm_clock_p5 mem_clock_median`

```
                    config  repeat  power_limit_mean_w  power_limit_min_w  power_limit_max_w  pre_power_limit_w  throttled_frac  power_capped_frac  sm_clock_p5  mem_clock_median  plateau_reached
         resnet50/baseline       0                  50                 50                 50                 50          0.5987             0.5987         1440              7001             True
         resnet50/baseline       1                  50                 50                 50                 50          0.5496             0.5496         1455              7001             True
         resnet50/baseline       2                  50                 50                 50                 50          0.5857             0.5857         1470              7001             True
         resnet50/baseline       3                  50                 50                 50                 50           0.558              0.558         1470              7001             True
         resnet50/baseline       4                  50                 50                 50                 50          0.5389             0.5389         1470              7001             True
 resnet50/stage1b_prefetch       0                  50                 50                 50                 50               1                  1         1500              7001             True
 resnet50/stage1b_prefetch       1                  50                 50                 50                 50          0.9965             0.9965         1530              7001             True
 resnet50/stage1b_prefetch       2                  50                 50                 50                 50               1                  1         1515              7001             True
 resnet50/stage1b_prefetch       3                  50                 50                 50                 50               1                  1         1515              7001             True
 resnet50/stage1b_prefetch       4                  50                 50                 50                 50               1                  1         1530              7001             True
     resnet50/stage3b_tf32       0                  50                 50                 50                 50               1                  1         1500              8001             True
     resnet50/stage3b_tf32       1                  50                 50                 50                 50               1                  1         1485              8001             True
     resnet50/stage3b_tf32       2                  50                 50                 50                 50               1                  1         1545              8001             True
     resnet50/stage3b_tf32       3                  50                 50                 50                 50               1                  1         1500              8001             True
     resnet50/stage3b_tf32       4                  50                 50                 50                 50               1                  1         1470              8001             True
resnet50/stage4c_fused_opt       0                  50                 50                 50                 50               1                  1         1620              8001             True
resnet50/stage4c_fused_opt       1                  50                 50                 50                 50               1                  1         1590              8001             True
resnet50/stage4c_fused_opt       2                  50                 50                 50                 50               1                  1         1590              8001             True
resnet50/stage4c_fused_opt       3                  50                 50                 50                 50               1                  1         1620              8001             True
resnet50/stage4c_fused_opt       4                  50                 50                 50                 50               1                  1         1590              8001             True
```

```
mean per config (power_limit_mean_w: also min / max / cv across repeats)
                            runs  power_limit_mean_w  power_limit_mean_w_min  power_limit_mean_w_max  power_limit_mean_w_cv  power_limit_min_w  power_limit_max_w  pre_power_limit_w  throttled_frac  power_capped_frac  sm_clock_p5  mem_clock_median
config                                                                                                                                                                                                                                                
resnet50/baseline              5                  50                      50                      50                      0                 50                 50                 50          0.5662             0.5662         1461              7001
resnet50/stage1b_prefetch      5                  50                      50                      50                      0                 50                 50                 50          0.9993             0.9993         1518              7001
resnet50/stage3b_tf32          5                  50                      50                      50                      0                 50                 50                 50               1                  1         1500              8001
resnet50/stage4c_fused_opt     5                  50                      50                      50                      0                 50                 50                 50               1                  1         1602              8001
```
