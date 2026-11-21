# stages: resnet50/stage3, resnet50/stage2b

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-18 22:26
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3 resnet50/stage2b --summary --cols samples_per_s achieved_tflops pct_of_measured_peak peak_mem_reserved_mib warmup_s first_step_s temp_max sm_clock_median cpu_core_s_per_sample gpu_span_frac step_ms_p95 compute.precision`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                         runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  achieved_tflops  pct_of_measured_peak  peak_mem_reserved_mib  warmup_s  first_step_s  temp_max  sm_clock_median  cpu_core_s_per_sample  gpu_span_frac  step_ms_p95
config                                                                                                                                                                                                                                                                  
resnet50/stage2b_shards     5          117.8              117.7              117.9         0.0007736            2.861                  48.7                   6874     48.66        0.7479      75.4             1674                0.01022         0.9983        545.7
resnet50/stage3a_nosync     5          129.7              128.6              130.4          0.005465             3.15                 53.61                   6358     92.56        0.7141      71.8             1713               0.002012         0.9999        501.9
resnet50/stage3b_tf32       5          157.4              156.7              158.3          0.004157            3.822                 33.23                   6637     50.18        0.5059      73.4             1734               0.002121              1        417.5
resnet50/stage3c_bf16       5          274.8              274.1              275.3          0.001777            6.674                 27.95                   3545     46.31        0.3757      73.8             1740               0.001847         0.9999        239.6
```
