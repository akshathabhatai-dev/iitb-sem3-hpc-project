# step1_baseline

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 16:57
- command: `uv run python -m tools.query_results --suite step1_baseline --cols mem_clock_median samples_per_s compute.sync_every_step compute.cudnn_benchmark --summary`

```
mean per config (mem_clock_median: also min / max / cv across repeats)
                                    runs  mem_clock_median  mem_clock_median_min  mem_clock_median_max  mem_clock_median_cv  samples_per_s  compute.sync_every_step  compute.cudnn_benchmark
config                                                                                                                                                                                      
resnet50/r0_naive                      3              5471                  5471                  5471                    0          78.12                        1                        0
resnet50/s0_synthetic_gpu              3              5471                  5471                  5471                    0          118.2                        1                        0
resnet50/s1_synthetic_cpu_pageable     3              5471                  5471                  5471                    0          116.7                        1                        0
resnet50/s1_synthetic_cpu_pinned       3              5471                  5471                  5471                    0          116.4                        1                        0
resnet50/d0_naive_1thread              3              5471                  5471                  5471                    0           83.4                        1                        0
bert/b0_naive                          3              5471                  5471                  5471                    0          78.39                        1                        0
bert/s0_synthetic_gpu                  3              5471                  5471                  5471                    0          76.62                        1                        0
bert/s1_synthetic_cpu_pageable         3              5471                  5471                  5471                    0          76.53                        1                        0
```
