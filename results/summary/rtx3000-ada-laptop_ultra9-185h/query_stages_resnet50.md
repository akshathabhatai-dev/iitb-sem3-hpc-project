# stages: resnet50/

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 14:34
- command: `uv run python -m tools.query_results --machine rtx3000-ada-laptop_ultra9-185h --suite stages --config resnet50/ --summary --cols thermal_frac throttled_frac power_capped_frac temp_max cpu_pct_mean peak_mem_reserved_mib`

```
mean per config (thermal_frac: also min / max / cv across repeats)
                                runs  thermal_frac  thermal_frac_min  thermal_frac_max  thermal_frac_cv  throttled_frac  power_capped_frac  temp_max  cpu_pct_mean  peak_mem_reserved_mib
config                                                                                                                                                                                   
resnet50/baseline                  5      0.001456                 0          0.007282            2.236          0.7044             0.7044      67.6         42.98                   6776
resnet50/stage1a_workers           5             0                 0                 0              NaN          0.7212             0.7212        70         8.846                   6776
resnet50/stage1b_prefetch          5             0                 0                 0              NaN          0.7121             0.7121        69         12.26                   6854
resnet50/stage2a_uint8_gpu         5             0                 0                 0              NaN          0.6961             0.6961        69         12.42                   6874
resnet50/stage2b_shards            5             0                 0                 0              NaN          0.7142             0.7142      70.2         10.11                   6874
resnet50/stage3a_nosync            5             0                 0                 0              NaN          0.9422             0.9422        70         4.419                   6425
resnet50/stage3b_tf32              5        0.3014            0.2054            0.3872            0.234           0.971             0.6729      66.4         5.264                   6477
resnet50/stage3c_bf16              5       0.02461                 0           0.06463            1.372               1             0.9754      67.4         8.661                   3510
resnet50/stage4a_channels_last     5             0                 0                 0              NaN               1                  1      65.6         7.806                   3552
resnet50/stage4b_compile           5             0                 0                 0              NaN          0.9151             0.9151      64.6         9.859                   3940
resnet50/stage4c_fused_opt         5             0                 0                 0              NaN          0.9186             0.9186      66.6         8.013                   3930
```
