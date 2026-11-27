# stages: resnet50/

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-21 14:34
- command: `uv run python -m tools.query_results --machine rtx4060-laptop_ultra9-185h --suite stages --config resnet50/ --summary --cols thermal_frac throttled_frac power_capped_frac temp_max cpu_pct_mean peak_mem_reserved_mib`

```
mean per config (thermal_frac: also min / max / cv across repeats)
                                runs  thermal_frac  thermal_frac_min  thermal_frac_max  thermal_frac_cv  throttled_frac  power_capped_frac  temp_max  cpu_pct_mean  peak_mem_reserved_mib
config                                                                                                                                                                                   
resnet50/baseline                  5       0.05642                 0            0.0996           0.7271          0.5662             0.5662      71.8         58.11                   6776
resnet50/stage1a_workers           5             0                 0                 0              NaN          0.9234             0.9234      76.2         22.59                   6776
resnet50/stage1b_prefetch          5     0.0006969                 0          0.003484            2.236          0.9993             0.9993      76.2         19.17                   6854
resnet50/stage2a_uint8_gpu         5             0                 0                 0              NaN               1                  1      75.6         13.37                   6874
resnet50/stage2b_shards            5             0                 0                 0              NaN               1                  1      75.4          16.2                   6874
resnet50/stage3a_nosync            5             0                 0                 0              NaN               1                  1      71.8          12.5                   6358
resnet50/stage3b_tf32              5             0                 0                 0              NaN               1                  1      73.4         4.984                   6637
resnet50/stage3c_bf16              5             0                 0                 0              NaN               1                  1      73.8         7.378                   3545
resnet50/stage4a_channels_last     5             0                 0                 0              NaN               1                  1      73.6         10.38                   3550
resnet50/stage4b_compile           5             0                 0                 0              NaN               1                  1      73.6         8.871                   3940
resnet50/stage4c_fused_opt         5             0                 0                 0              NaN               1                  1      73.2         8.742                   3926
```
