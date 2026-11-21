# stages: resnet50/stage2a, resnet50/stage2b, resnet50/stage3a

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 16:54
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage2a resnet50/stage2b resnet50/stage3a --cols samples_per_s mem_clock_median sm_clock_median sm_clock_p5 throttled_frac power_limit_mean_w temp_max`

```
                    config  repeat  samples_per_s  mem_clock_median  sm_clock_median  sm_clock_p5  throttled_frac  power_limit_mean_w  temp_max  plateau_reached
resnet50/stage2a_uint8_gpu       0          117.8              5471             1800         1500          0.6655               49.52        67             True
resnet50/stage2a_uint8_gpu       1          116.9              5471             1770         1335          0.7619               48.33        69             True
resnet50/stage2a_uint8_gpu       2          117.6              5471             1785         1470          0.6724               49.69        69             True
resnet50/stage2a_uint8_gpu       3          117.6              5471             1815         1455          0.6871               49.75        70             True
resnet50/stage2a_uint8_gpu       4          117.7              5471             1800         1515          0.6939               49.56        70             True
   resnet50/stage2b_shards       0          117.8              5471             1800         1515          0.7031               49.82        68             True
   resnet50/stage2b_shards       1          117.5              5471             1785         1500          0.7143               49.56        70             True
   resnet50/stage2b_shards       2          117.4              5471             1770         1470          0.7492               49.62        71             True
   resnet50/stage2b_shards       3          117.5              5471             1770         1455          0.6792               49.95        71             True
   resnet50/stage2b_shards       4          117.4              5471             1770         1515          0.7254               49.83        71             True
   resnet50/stage3a_nosync       0          144.5              7001             1590         1455               1               49.97        68             True
   resnet50/stage3a_nosync       1          142.1              7001             1605         1425          0.9866               49.63        70             True
   resnet50/stage3a_nosync       2          131.4              5471             1755         1455          0.8215               49.96        70             True
   resnet50/stage3a_nosync       3          138.7              7001             1635         1440          0.9027               49.97        71             True
   resnet50/stage3a_nosync       4          142.9              7001             1545         1425               1                49.9        71             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  mem_clock_median  sm_clock_median  sm_clock_p5  throttled_frac  power_limit_mean_w  temp_max
config                                                                                                                                                                                               
resnet50/stage2a_uint8_gpu     5          117.5              116.9              117.8          0.003186              5471             1794         1455          0.6961               49.37        69
resnet50/stage2b_shards        5          117.5              117.4              117.8          0.001459              5471             1779         1491          0.7142               49.76      70.2
resnet50/stage3a_nosync        5          139.9              131.4              144.5           0.03729              6695             1626         1440          0.9422               49.89        70
```
