# stages: resnet50/baseline, resnet50/stage1b, resnet50/stage3b, resnet50/stage4c

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 14:34
- command: `uv run python -m tools.query_results --machine rtx3000-ada-laptop_ultra9-185h --suite stages --config resnet50/baseline resnet50/stage1b resnet50/stage3b resnet50/stage4c --cols power_limit_mean_w power_limit_min_w power_limit_max_w pre_power_limit_w throttled_frac power_capped_frac sm_clock_p5 mem_clock_median`

```
                    config  repeat  power_limit_mean_w  power_limit_min_w  power_limit_max_w  pre_power_limit_w  throttled_frac  power_capped_frac  sm_clock_p5  mem_clock_median  plateau_reached
         resnet50/baseline       0               37.27                 35              43.26                 35           0.711              0.711         1080              5471             True
         resnet50/baseline       1               39.98              36.65              43.05              39.28          0.6857             0.6857         1215              5471             True
         resnet50/baseline       2               35.06                 35              38.48                 35            0.74               0.74         1080              5471             True
         resnet50/baseline       3               40.01              36.31              43.38              40.44          0.6935             0.6935         1215              5471             True
         resnet50/baseline       4               40.07                 35               47.7              39.29          0.6917             0.6917         1155              5471             True
 resnet50/stage1b_prefetch       0               49.81              47.92                 50                 35          0.6849             0.6849         1485              5471             True
 resnet50/stage1b_prefetch       2               49.85              48.59                 50              37.13          0.7148             0.7148         1485              5471             True
 resnet50/stage1b_prefetch       3               49.77               48.5                 50              42.65          0.7045             0.7045         1485              5471             True
     resnet50/stage3b_tf32       0               49.64              46.87                 50                 35               1             0.7946         1200              7801             True
     resnet50/stage3b_tf32       1               48.94              42.53                 50                 35           0.936             0.6936          735              7801             True
     resnet50/stage3b_tf32       2               48.73              39.85                 50              36.66          0.9562              0.569         1110              7801             True
     resnet50/stage3b_tf32       3               48.65              41.42                 50                 35          0.9899             0.6532          735              7801             True
     resnet50/stage3b_tf32       4               48.92              44.85                 50                 35          0.9729             0.6542          735              7801             True
resnet50/stage4c_fused_opt       0               49.89               48.4                 50              35.01          0.8771             0.8771         1695              7001             True
resnet50/stage4c_fused_opt       1               49.79              46.61                 50              39.62          0.9283             0.9283         1695              7001             True
resnet50/stage4c_fused_opt       2               49.94              48.98                 50              40.96          0.9215             0.9215         1695              7001             True
resnet50/stage4c_fused_opt       3               49.93              48.86                 50              40.09          0.9452             0.9452         1680              7001             True
resnet50/stage4c_fused_opt       4               49.92              48.45                 50              42.01           0.921              0.921         1695              7001             True
 resnet50/stage1b_prefetch       1                49.3              44.13                 50                 35          0.7534             0.7534         1515              5471             True
 resnet50/stage1b_prefetch       4               49.32              41.87                 50                 35          0.7031             0.7031         1440              5471             True
```

```
mean per config (power_limit_mean_w: also min / max / cv across repeats)
                            runs  power_limit_mean_w  power_limit_mean_w_min  power_limit_mean_w_max  power_limit_mean_w_cv  power_limit_min_w  power_limit_max_w  pre_power_limit_w  throttled_frac  power_capped_frac  sm_clock_p5  mem_clock_median
config                                                                                                                                                                                                                                                
resnet50/baseline              5               38.48                   35.06                   40.07                0.05855              35.59              43.17               37.8          0.7044             0.7044         1149              5471
resnet50/stage1b_prefetch      5               49.61                    49.3                   49.85               0.005587               46.2                 50              36.96          0.7121             0.7121         1482              5471
resnet50/stage3b_tf32          5               48.98                   48.65                   49.64               0.007961               43.1                 50              35.33           0.971             0.6729          903              7801
resnet50/stage4c_fused_opt     5                49.9                   49.79                   49.94               0.001216              48.26                 50              39.54          0.9186             0.9186         1692              7001
```
