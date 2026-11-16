# step2_cold

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 18:01
- command: `uv run python -m tools.query_results --suite step2_cold --cols samples_per_s`

```
                    config  repeat  samples_per_s  plateau_reached
   resnet50/stage2b_shards       0          117.3             True
   resnet50/stage2b_shards       1          117.5             True
   resnet50/stage2b_shards       2          117.3             True
resnet50/stage2a_uint8_gpu       0          117.8             True
resnet50/stage2a_uint8_gpu       1          117.5             True
resnet50/stage2a_uint8_gpu       2          117.9             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv
config                                                                                                 
resnet50/stage2b_shards        3          117.4              117.3              117.5         0.0009187
resnet50/stage2a_uint8_gpu     3          117.8              117.5              117.9          0.002132
```
