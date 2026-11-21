# stages: resnet50/stage1b

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 12:15
- command: `uv run python -m tools.query_results --suite stages --config resnet50/stage1b --cols samples_per_s run_id`

```
                   config  repeat  samples_per_s                              run_id  plateau_reached
resnet50/stage1b_prefetch       0          117.8 stage1b_prefetch-r0-20261114-131229             True
resnet50/stage1b_prefetch       1          41.88 stage1b_prefetch-r1-20261114-131503             True
resnet50/stage1b_prefetch       2            118 stage1b_prefetch-r2-20261114-131904             True
resnet50/stage1b_prefetch       3          117.8 stage1b_prefetch-r3-20261114-132130             True
resnet50/stage1b_prefetch       4          32.12 stage1b_prefetch-r4-20261114-132359             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                           runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv
config                                                                                                
resnet50/stage1b_prefetch     5          85.51              32.12                118            0.5194
```
