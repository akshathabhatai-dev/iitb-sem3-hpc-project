# stages: resnet50/

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 09:21
- command: `uv run python -m tools.query_results --suite stages --config resnet50/ --summary`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                                runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean
config                                                                                                                                                                                                                                             
resnet50/baseline                  5             79              75.58              80.97           0.02891        804.7          0.2784         0.7212            1.919             1560         31.03               38.48      67.6         42.98
resnet50/stage1a_workers           5          112.9              110.9              113.4          0.009592        567.4         0.00101         0.9988            2.741             1776         46.29               48.43        70         8.846
resnet50/stage1b_prefetch          5          85.51              32.12                118            0.5194        543.4       0.0008265          1.002            2.077             1785         48.08               49.15        71         12.26
resnet50/stage2a_uint8_gpu         5          117.5              116.9              117.8          0.003186        543.6        0.001418         0.9983            2.854             1794         48.22               49.37        69         12.42
resnet50/stage2b_shards            5          117.5              117.4              117.8          0.001459        544.4        0.001367         0.9984            2.855             1779         48.33               49.76      70.2         10.11
resnet50/stage3a_nosync            5          139.9              131.4              144.5           0.03729        459.2        0.001028         0.9999            3.398             1626         49.42               49.89        70         4.419
resnet50/stage3b_tf32              5          181.2              178.7              188.2           0.02235        348.5        0.001296         0.9999            4.402             1479         46.79               48.98      66.4         5.264
resnet50/stage3c_bf16              5          338.8              336.4              341.5          0.005742        187.9        0.002876         0.9998            8.228             1551         49.43               49.63      67.4         8.661
resnet50/stage4a_channels_last     5          412.7              410.9              413.7          0.002962        153.4        0.003268         0.9999            10.02             1560         49.89               49.89      65.6         7.806
resnet50/stage4b_compile           5          427.6              421.1              432.2          0.009481        152.1        0.003695         0.9999            10.38             1770         49.45               49.62      64.6         9.859
resnet50/stage4c_fused_opt         5          434.6              434.2              435.3          0.001114        144.1        0.003504         0.9999            10.56             1839          49.7                49.9      66.6         8.013
```
