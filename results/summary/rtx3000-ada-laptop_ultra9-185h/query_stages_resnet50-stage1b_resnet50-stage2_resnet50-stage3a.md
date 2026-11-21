# stages: resnet50/stage1b, resnet50/stage2, resnet50/stage3a

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 16:52
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage1b resnet50/stage2 resnet50/stage3a --summary`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean
config                                                                                                                                                                                                                                         
resnet50/stage1b_prefetch      5          85.51              32.12                118            0.5194        543.4       0.0008265          1.002            2.077             1785         48.08               49.15        71         12.26
resnet50/stage2a_uint8_gpu     5          117.5              116.9              117.8          0.003186        543.6        0.001418         0.9983            2.854             1794         48.22               49.37        69         12.42
resnet50/stage2b_shards        5          117.5              117.4              117.8          0.001459        544.4        0.001367         0.9984            2.855             1779         48.33               49.76      70.2         10.11
resnet50/stage3a_nosync        5          139.9              131.4              144.5           0.03729        459.2        0.001028         0.9999            3.398             1626         49.42               49.89        70         4.419
```
