# stages: stage4c

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 16:41
- command: `uv run python -m tools.query_results --suite stages --config stage4c --summary --cols samples_per_s opt_ms_mean fwd_ms_mean bwd_ms_mean`

```
mean per config (samples_per_s: also min / max / cv across repeats)
                            runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  opt_ms_mean  fwd_ms_mean  bwd_ms_mean
config                                                                                                                                        
resnet50/stage4c_fused_opt     5            358              356.9              358.8          0.002207         2.11        55.44        121.2
```
