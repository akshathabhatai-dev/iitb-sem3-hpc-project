# stages: resnet50/stage4b, resnet50/stage4c

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 09:21
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4b resnet50/stage4c --cols samples_per_s cpu_pct_mean mem_clock_median step_ms_p95 step_ms_p50`

```
                    config  repeat  samples_per_s  cpu_pct_mean  mem_clock_median  step_ms_p95  step_ms_p50  plateau_reached
  resnet50/stage4b_compile       0          432.2         8.004              7001          154        150.8             True
  resnet50/stage4b_compile       1          427.7         8.081              7001        154.1        152.3             True
  resnet50/stage4b_compile       2          428.7         8.034              7001        154.1        152.2             True
  resnet50/stage4b_compile       3          428.2         7.854              7001          154        152.2             True
  resnet50/stage4b_compile       4          421.1         17.32              7001        156.4        152.8             True
resnet50/stage4c_fused_opt       0          435.3          7.75              7001        153.5        143.9             True
resnet50/stage4c_fused_opt       1            435         8.474              7001        153.8        143.9             True
resnet50/stage4c_fused_opt       2          434.2         7.919              7001        153.6        144.2             True
resnet50/stage4c_fused_opt       3          434.2          7.96              7001        153.7          144             True
resnet50/stage4c_fused_opt       4          434.6          7.96              7001        153.5        144.6             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  cpu_pct_mean  mem_clock_median  step_ms_p95  step_ms_p50
config                                                                                                                                                           
resnet50/stage4b_compile       5          427.6              421.1              432.2          0.009481         9.859              7001        154.5        152.1
resnet50/stage4c_fused_opt     5          434.6              434.2              435.3          0.001114         8.013              7001        153.6        144.1
```
