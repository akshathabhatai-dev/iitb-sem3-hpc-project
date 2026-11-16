# stages: resnet50/

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 18:01
- command: `uv run python -m tools.query_results --suite stages --config resnet50/ --cols samples_per_s cpu_core_s_per_sample peak_mem_reserved_mib sm_clock_median`

```
                    config  repeat  samples_per_s  cpu_core_s_per_sample  peak_mem_reserved_mib  sm_clock_median  plateau_reached
         resnet50/baseline       0          67.26                 0.1484                   6776             1935             True
         resnet50/baseline       1          64.58                 0.1568                   6776             2055             True
         resnet50/baseline       2          62.01                 0.1647                   6776             2055             True
         resnet50/baseline       3          62.28                 0.1631                   6776             2010             True
         resnet50/baseline       4           63.8                 0.1595                   6776             2085             True
  resnet50/stage1a_workers       0          90.11                0.02529                   6776             1755             True
  resnet50/stage1a_workers       1          96.19                0.02077                   6776             1740             True
  resnet50/stage1a_workers       2          99.08                0.01874                   6776             1710             True
  resnet50/stage1a_workers       3          103.9                0.01679                   6776             1710             True
  resnet50/stage1a_workers       4            109                0.01439                   6776             1710             True
 resnet50/stage1b_prefetch       0          116.4                0.02222                   6854             1635             True
 resnet50/stage1b_prefetch       1            116                0.02078                   6854             1680             True
 resnet50/stage1b_prefetch       2            117                0.01639                   6854             1650             True
 resnet50/stage1b_prefetch       3          117.4                0.01571                   6854             1650             True
 resnet50/stage1b_prefetch       4            118                0.01479                   6854             1680             True
resnet50/stage2a_uint8_gpu       0          117.3                0.01121                   6874             1665             True
resnet50/stage2a_uint8_gpu       1          117.8                0.01152                   6874             1680             True
resnet50/stage2a_uint8_gpu       2          117.9                0.01144                   6874             1680             True
resnet50/stage2a_uint8_gpu       3          117.8                0.01148                   6874             1680             True
resnet50/stage2a_uint8_gpu       4          117.6                0.01446                   6874             1680             True
   resnet50/stage2b_shards       0          117.7               0.009741                   6874             1650             True
   resnet50/stage2b_shards       1          117.7                0.01059                   6874             1680             True
   resnet50/stage2b_shards       2          117.9               0.009928                   6874             1680             True
   resnet50/stage2b_shards       3          117.8                 0.0104                   6874             1680             True
   resnet50/stage2b_shards       4          117.9                0.01042                   6874             1680             True
   resnet50/stage3a_nosync       0          128.6               0.002181                   6454             1770             True
   resnet50/stage3a_nosync       1          130.2               0.001931                   5972             1680             True
   resnet50/stage3a_nosync       2          130.4               0.001933                   6454             1680             True
   resnet50/stage3a_nosync       3          129.5               0.001985                   6454             1740             True
   resnet50/stage3a_nosync       4          129.7                0.00203                   6454             1695             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  cpu_core_s_per_sample  peak_mem_reserved_mib  sm_clock_median
config                                                                                                                                                                
resnet50/baseline              5          63.99              62.01              67.26           0.03305                 0.1585                   6776             2028
resnet50/stage1a_workers       5          99.65              90.11                109           0.07248                 0.0192                   6776             1725
resnet50/stage1b_prefetch      5            117                116                118          0.006597                0.01798                   6854             1659
resnet50/stage2a_uint8_gpu     5          117.7              117.3              117.9          0.001935                0.01202                   6874             1677
resnet50/stage2b_shards        5          117.8              117.7              117.9         0.0007736                0.01022                   6874             1674
resnet50/stage3a_nosync        5          129.7              128.6              130.4          0.005465               0.002012                   6358             1713
```
