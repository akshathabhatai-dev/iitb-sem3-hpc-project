# stages: resnet50/stage4a, resnet50/stage4b

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-17 06:21
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage4a resnet50/stage4b --cols samples_per_s mem_clock_median sm_clock_median power_mean_w gpu_step_ms_p50 fwd_ms_mean bwd_ms_mean opt_ms_mean first_step_s recompiles_in_window dynamo_unique_graphs peak_mem_reserved_mib`

```
                        config  repeat  samples_per_s  mem_clock_median  sm_clock_median  power_mean_w  gpu_step_ms_p50  fwd_ms_mean  bwd_ms_mean  opt_ms_mean  first_step_s  recompiles_in_window  dynamo_unique_graphs  peak_mem_reserved_mib  plateau_reached
resnet50/stage4a_channels_last       0          413.6              7801             1575         49.82            154.8        56.79         92.1        5.816        0.2352                     0                     0                   3552             True
resnet50/stage4a_channels_last       1          410.9              7801             1545          49.8            155.4        57.22        92.65        5.844        0.2335                     0                     0                   3552             True
resnet50/stage4a_channels_last       2          413.4              7801             1560         49.95            154.8        56.88        92.07        5.814        0.2213                     0                     0                   3552             True
resnet50/stage4a_channels_last       3          412.1              7801             1560         49.93            155.3        56.98        92.48        5.818        0.3513                     0                     0                   3552             True
resnet50/stage4a_channels_last       4          413.7              7801             1560         49.95            154.5        56.74        92.09        5.817        0.2594                     0                     0                   3552             True
      resnet50/stage4b_compile       0          432.2              7001             1725          49.6            150.2        41.15        100.6        6.279         5.707                     0                     1                   3940             True
      resnet50/stage4b_compile       1          427.7              7001             1785         49.68              151        41.48        101.7          6.4         2.831                     0                     1                   3940             True
      resnet50/stage4b_compile       2          428.7              7001             1770         49.64            150.9        41.33        101.6        6.364         2.963                     0                     1                   3940             True
      resnet50/stage4b_compile       3          428.2              7001             1770         49.71            150.9        41.43        101.6        6.395         2.772                     0                     1                   3938             True
      resnet50/stage4b_compile       4          421.1              7001             1800         48.59            151.4         41.8        103.6        6.587          2.74                     0                     1                   3940             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                                runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  mem_clock_median  sm_clock_median  power_mean_w  gpu_step_ms_p50  fwd_ms_mean  bwd_ms_mean  opt_ms_mean  first_step_s  recompiles_in_window  dynamo_unique_graphs  peak_mem_reserved_mib
config                                                                                                                                                                                                                                                                                               
resnet50/stage4a_channels_last     5          412.7              410.9              413.7          0.002962              7801             1560         49.89            154.9        56.92        92.28        5.822        0.2602                     0                     0                   3552
resnet50/stage4b_compile           5          427.6              421.1              432.2          0.009481              7001             1770         49.45            150.9        41.44        101.8        6.405         3.402                     0                     1                   3940
```
