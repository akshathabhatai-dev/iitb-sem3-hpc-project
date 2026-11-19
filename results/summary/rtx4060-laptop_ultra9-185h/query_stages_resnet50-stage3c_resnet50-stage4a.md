# stages: resnet50/stage3c, resnet50/stage4a

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 10:48
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage3c resnet50/stage4a --summary --cols samples_per_s peak_mem_reserved_mib first_step_s warmup_s temp_max gpu_span_frac cpu_pct_mean achieved_tflops pct_of_measured_peak step_ms_p95`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                                runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  peak_mem_reserved_mib  first_step_s  warmup_s  temp_max  gpu_span_frac  cpu_pct_mean  achieved_tflops  pct_of_measured_peak  step_ms_p95
config                                                                                                                                                                                                                                               
resnet50/stage3c_bf16              5          274.8              274.1              275.3          0.001777                   3545        0.3757     46.31      73.8         0.9999         7.378            6.674                 27.95        239.6
resnet50/stage4a_channels_last     5          327.1              322.6              329.6          0.008575                   3550        0.2687     46.31      73.6         0.9999         10.38            7.945                 33.27          205
```
