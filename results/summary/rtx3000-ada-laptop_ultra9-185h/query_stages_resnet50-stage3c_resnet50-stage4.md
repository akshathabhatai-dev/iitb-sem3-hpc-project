# stages: resnet50/stage3c, resnet50/stage4

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-17 06:01
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3c resnet50/stage4 --cols samples_per_s mem_clock_median sm_clock_median fwd_ms_mean bwd_ms_mean opt_ms_mean gpu_step_ms_p50 cpu_pct_mean --summary`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                                runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  mem_clock_median  sm_clock_median  fwd_ms_mean  bwd_ms_mean  opt_ms_mean  gpu_step_ms_p50  cpu_pct_mean
config                                                                                                                                                                                                              
resnet50/stage3c_bf16              5          338.8              336.4              341.5          0.005742              7801             1551           67        115.6        6.231              188         8.661
resnet50/stage4a_channels_last     5          412.7              410.9              413.7          0.002962              7801             1560        56.92        92.28        5.822            154.9         7.806
resnet50/stage4b_compile           5          427.6              421.1              432.2          0.009481              7001             1770        41.44        101.8        6.405            150.9         9.859
resnet50/stage4c_fused_opt         5          434.6              434.2              435.3          0.001114              7001             1839        41.75          103        2.417            147.2         8.013
```
