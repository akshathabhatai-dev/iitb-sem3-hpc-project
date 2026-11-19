# loader_supply

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 15:40
- command: `uv run python -m tools.query_results --suite loader_supply`

```
                    config                             config_file git_sha  preflight_failures           timestamp config_hash  num_workers  images_per_s  cpu_core_ms_per_image  system_cpu_pct  window_s
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  5cf4772bc2            0         228.6                  68.52            81.6     30.23
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  f441339198            1         247.9                  4.021            13.4     30.21
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  0806a7c010            2         427.1                  4.351            18.5     30.27
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  3647aa95d6            4           740                  5.205            27.8      30.1
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  2fe28082ea            6          1008                  5.868            38.7     30.16
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  f421df80c2            8          1222                  6.345              52     30.06
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  f4348ac146           10          1406                   6.85            65.8     30.05
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  76f6c6f0ae           12          1563                  7.176            76.3     30.06
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  a6d6251571           16          1742                  7.933            89.8     30.02
         resnet50/baseline          configs/resnet50/baseline.toml 38d1985                 NaN 2026-11-15T18:50:43  e26f8cd073           20          1800                  8.195              91     30.04
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  da32228356            0         274.8                  49.98            72.6     30.04
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  9fa1c91f22            1         385.2                  2.506            13.9     30.07
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  1cd7a490f8            2         686.7                  2.732            18.8     30.01
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  19457f8eab            4          1410                  2.752            33.3     30.13
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  61b38163fe            6          1747                  3.277            42.2     30.15
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  88417708c2            8          2103                  3.684            51.6     30.22
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  ba908b0cae           10          2367                  4.024            62.3     30.21
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  967af4f883           12          2630                  4.375            69.9     30.25
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  3c2ba8922e           16          2740                  5.351            85.4     30.25
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 38d1985                 NaN 2026-11-15T19:05:15  95e4d11ea5           20          2813                  5.538            90.3      30.1
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  edf4ea2cce            0         702.9                  22.62            80.6     30.05
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  68009ce141            1         851.3                  1.261            12.9     30.07
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  e8edb456ee            2          1653                  1.265            21.2     30.05
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  0f749941cd            4          3115                  1.347            28.1     30.08
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  b6708d11ac            6          3989                  1.556            37.6        30
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  fb11ec5693            8          4608                  1.775            47.5     30.04
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  e6a1f7c367           10          5102                  1.963            56.3     30.03
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  a8722245db           12          5192                  2.229            63.4     30.07
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  e5898810ea           16          5932                  2.638            83.4      30.1
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 38d1985                 NaN 2026-11-15T19:17:58  3ee6a347de           20          5894                  2.829            89.4        30
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  886e0f3fee            0           785                  20.27            75.1        30
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  3a59c77932            1         866.6                  1.221             7.9     30.06
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  813ffb2acc            2          1779                  1.201            12.9        30
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  8f433271fb            4          2960                  1.403            22.8     30.01
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  b91118f47d            6          3849                  1.593            31.8     30.05
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  6d10cbb6c5            8          4551                  1.795            41.2     30.07
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  9f7234c10f           10          5040                   1.97            51.4     30.03
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  cf20a0b2c2           12          5382                  2.195            58.4        30
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  6363a303d1           16          6145                  2.606            77.3     30.03
resnet50/stage4c_fused_opt configs/resnet50/stage4c_fused_opt.toml e72cd72                 NaN 2026-11-19T13:44:50  e7610bcc83           20          5648                  2.894            85.8     30.04
```

```
mean per config (preflight_failures: also min / max / cv across repeats)
                            runs  preflight_failures  preflight_failures_min  preflight_failures_max  preflight_failures_cv  num_workers  images_per_s  cpu_core_ms_per_image  system_cpu_pct  window_s
config                                                                                                                                                                                                 
resnet50/baseline             10                 NaN                     NaN                     NaN                    NaN          7.9          1038                  12.45           55.49     30.12
resnet50/stage2a_uint8_gpu    10                 NaN                     NaN                     NaN                    NaN          7.9          1716                  8.422           54.03     30.14
resnet50/stage2b_shards       10                 NaN                     NaN                     NaN                    NaN          7.9          3704                  3.948           52.04     30.05
resnet50/stage4c_fused_opt    10                 NaN                     NaN                     NaN                    NaN          7.9          3701                  3.714           46.46     30.03
```
