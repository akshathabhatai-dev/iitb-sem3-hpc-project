# step1_cold: resnet50/baseline

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-21 15:23
- command: `uv run python -m tools.query_results --suite step1_cold --config resnet50/baseline --cols samples_per_s timestamp git_sha cpu_pct_mean data_wait_frac sm_clock_median`

```
           config  repeat  samples_per_s           timestamp git_sha  cpu_pct_mean  data_wait_frac  sm_clock_median  plateau_reached
resnet50/baseline       0          73.58 2026-10-27T22:44:56 4e5e36d         47.65          0.3794             1770             True
resnet50/baseline       1          68.09 2026-10-27T22:48:06 4e5e36d          54.5          0.4263             1860             True
resnet50/baseline       2          71.99 2026-10-27T22:50:46 4e5e36d         49.13           0.397             1800             True
resnet50/baseline       0          70.35 2026-11-13T19:41:54 4e5e36d         50.04          0.4038             1830             True
resnet50/baseline       1          64.21 2026-11-13T19:44:55 4e5e36d         55.71          0.4592             2055             True
resnet50/baseline       2          51.57 2026-11-13T19:47:42 4e5e36d         62.67          0.5617             2205             True
resnet50/baseline       0          71.92 2026-11-13T20:10:56 1edb82d         49.79          0.3944             1845             True
resnet50/baseline       1          71.57 2026-11-13T20:13:54 1edb82d         49.69          0.4013             1890             True
resnet50/baseline       2          70.82 2026-11-13T20:16:32 1edb82d          49.5          0.4062             1890             True
resnet50/baseline       0          74.24 2026-11-13T20:29:34 1edb82d         48.01          0.3738             1815             True
resnet50/baseline       1          72.09 2026-11-13T20:32:34 1edb82d         49.24          0.3969             1860             True
resnet50/baseline       2          70.86 2026-11-13T20:35:18 1edb82d         49.67          0.4047             1890             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                   runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  cpu_pct_mean  data_wait_frac  sm_clock_median
config                                                                                                                                       
resnet50/baseline    12          69.27              51.57              74.24           0.08889          51.3          0.4171             1892
```
