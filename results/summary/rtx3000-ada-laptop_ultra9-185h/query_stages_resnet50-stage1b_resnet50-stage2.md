# stages: resnet50/stage1b, resnet50/stage2

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 12:32
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage1b resnet50/stage2 --cols cpu_core_s_per_sample cpu_pct_mean samples_per_s h2d_ms_mean power_limit_mean_w sm_clock_median`

```
                    config  repeat  cpu_core_s_per_sample  cpu_pct_mean  samples_per_s  h2d_ms_mean  power_limit_mean_w  sm_clock_median  plateau_reached
 resnet50/stage1b_prefetch       0                0.01393          11.1          117.8      0.03108               49.81             1815             True
 resnet50/stage1b_prefetch       1                0.01414         13.71          41.88      0.02981               48.34             1770             True
 resnet50/stage1b_prefetch       2                0.01355         11.08            118      0.02891               49.85             1800             True
 resnet50/stage1b_prefetch       3                0.01371         11.24          117.8      0.03024               49.77             1770             True
 resnet50/stage1b_prefetch       4                0.01461         14.19          32.12      0.03519               47.96             1770             True
resnet50/stage2a_uint8_gpu       0                0.01136         10.99          117.8         0.03               49.52             1800             True
resnet50/stage2a_uint8_gpu       1                0.01265         19.89          116.9      0.02924               48.33             1770             True
resnet50/stage2a_uint8_gpu       2                 0.0114          10.4          117.6      0.03097               49.69             1785             True
resnet50/stage2a_uint8_gpu       3                0.01142          10.2          117.6      0.03303               49.75             1815             True
resnet50/stage2a_uint8_gpu       4                0.01141         10.61          117.7      0.03014               49.56             1800             True
```

```
mean per config (cpu_core_s_per_sample: also min / max / cv across repeats)
                            runs  cpu_core_s_per_sample  cpu_core_s_per_sample_min  cpu_core_s_per_sample_max  cpu_core_s_per_sample_cv  cpu_pct_mean  samples_per_s  h2d_ms_mean  power_limit_mean_w  sm_clock_median
config                                                                                                                                                                                                                
resnet50/stage1b_prefetch      5                0.01399                    0.01355                    0.01461                   0.02939         12.26          85.51      0.03105               49.15             1785
resnet50/stage2a_uint8_gpu     5                0.01165                    0.01136                    0.01265                   0.04803         12.42          117.5      0.03067               49.37             1794
```
