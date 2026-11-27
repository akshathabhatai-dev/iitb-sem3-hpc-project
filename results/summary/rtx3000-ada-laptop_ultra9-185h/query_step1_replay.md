# step1_replay

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 14:34
- command: `uv run python -m tools.query_results --machine rtx3000-ada-laptop_ultra9-185h --suite step1_replay --summary`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                        runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean
config                                                                                                                                                                                                                                     
resnet50/r0_naive          3          79.46              77.58              80.74           0.02092        804.1          0.2741         0.7255             1.93             1605         30.93               38.57        65         41.95
resnet50/s0_replay_gpu     3          118.3              118.2              118.4         0.0008467        540.9        5.89e-05         0.9999            2.873             1815         48.49               49.82        67          6.82
resnet50/s1_replay_cpu     3          116.9              116.8              116.9         0.0002619        547.8       5.782e-05         0.9999            2.838             1825         47.55               49.86        67         6.934
bert/b0_naive              3          78.78              78.58              79.04          0.003037          407         0.01408         0.9856            5.282             1595         49.71               49.98     70.33         6.337
bert/s0_replay_gpu         3          79.64              79.53              79.78          0.001618        402.4       8.082e-05         0.9999             5.34             1590         49.93               49.97     70.33         6.387
bert/s1_replay_cpu         3          79.64              79.56              79.69         0.0009068        402.2       8.021e-05         0.9999             5.34             1600         49.84               49.95     70.33         6.588
```
