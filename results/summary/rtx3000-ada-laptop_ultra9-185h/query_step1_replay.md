# step1_replay

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 16:57
- command: `uv run python -m tools.query_results --suite step1_replay --cols mem_clock_median samples_per_s sm_clock_median compute.sync_every_step compute.cudnn_benchmark data.source --summary`

```
mean per config (mem_clock_median: also min / max / cv across repeats)
                        runs  mem_clock_median  mem_clock_median_min  mem_clock_median_max  mem_clock_median_cv  samples_per_s  sm_clock_median  compute.sync_every_step  compute.cudnn_benchmark
config                                                                                                                                                                                           
resnet50/r0_naive          3              5471                  5471                  5471                    0          79.46             1605                        1                        0
resnet50/s0_replay_gpu     3              5471                  5471                  5471                    0          118.3             1815                        1                        0
resnet50/s1_replay_cpu     3              5471                  5471                  5471                    0          116.9             1825                        1                        0
bert/b0_naive              3              5471                  5471                  5471                    0          78.78             1595                        1                        0
bert/s0_replay_gpu         3              5471                  5471                  5471                    0          79.64             1590                        1                        0
bert/s1_replay_cpu         3              5471                  5471                  5471                    0          79.64             1600                        1                        0
```
