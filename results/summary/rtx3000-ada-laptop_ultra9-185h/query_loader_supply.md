# loader_supply

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 14:34
- command: `uv run python -m tools.query_results --machine rtx3000-ada-laptop_ultra9-185h --suite loader_supply`

```
                    config                             config_file git_sha  preflight_failures           timestamp config_hash  num_workers  images_per_s  cpu_core_ms_per_image  system_cpu_pct  window_s
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  5cf4772bc2            0         293.9                   53.7            75.5     30.05
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  f441339198            1           272                  3.704             6.2     30.12
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  0806a7c010            2           561                  3.604            10.9        30
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  3647aa95d6            4           988                  4.139            22.2     30.19
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  2fe28082ea            6          1326                  4.629            32.9     30.03
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  f421df80c2            8          1546                  5.263            42.4     30.31
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  f4348ac146           10          1547                  6.552            67.7        30
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  76f6c6f0ae           12          1885                  6.433            61.7     30.08
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  a6d6251571           16          2203                  7.319            81.2     30.09
         resnet50/baseline          configs/resnet50/baseline.toml 158eb5a                 NaN 2026-11-10T16:41:21  e26f8cd073           20          2345                  7.882            90.9     30.02
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  da32228356            0           382                  41.49            73.5     30.16
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  9fa1c91f22            1           472                  2.207             6.4      30.1
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  1cd7a490f8            2         922.2                  2.256            11.7     30.12
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  19457f8eab            4          1619                  2.546            23.3     30.05
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  61b38163fe            6          2088                  2.979            34.7      30.1
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  88417708c2            8          2446                  3.383            44.2     30.12
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  ba908b0cae           10          2660                  3.839            56.3     30.15
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  967af4f883           12          2770                   4.39            65.4     30.01
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  3c2ba8922e           16          3332                  4.862              84      30.1
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml 158eb5a                 NaN 2026-11-10T16:53:20  95e4d11ea5           20          3451                  5.139            89.7     30.07
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  edf4ea2cce            0         814.6                  19.54            73.8     30.01
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  68009ce141            1         926.6                  1.168             6.2     30.05
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  e8edb456ee            2          1562                  1.352            21.9     30.08
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  0f749941cd            4          2797                  1.512            21.5     30.02
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  b6708d11ac            6          4085                  1.517            30.5     30.08
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  fb11ec5693            8          4859                   1.68            38.7      30.1
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  e6a1f7c367           10          5069                  1.982            51.8     30.01
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  a8722245db           12          5653                  2.111            56.6     30.01
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  e5898810ea           16          5636                  2.791            84.3     30.07
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml 158eb5a                 NaN 2026-11-10T17:03:33  3ee6a347de           20          5568                  2.766            82.4     30.06
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  5cf4772bc2            0         311.7                  50.59            76.2     30.18
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  f441339198            1         285.6                  3.556             9.2     30.02
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  0806a7c010            2         546.1                  3.698            14.1        30
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  3647aa95d6            4         980.4                  4.181            25.5     30.03
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  2fe28082ea            6          1309                  4.696            35.7     30.01
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  f421df80c2            8          1527                  5.325            45.6     30.09
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  f4348ac146           10          1724                  5.864            54.9     30.02
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  76f6c6f0ae           12          1902                  6.327            64.2     30.08
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  a6d6251571           16          2229                  7.185            82.9     30.12
         resnet50/baseline          configs/resnet50/baseline.toml cf440f7                 NaN 2026-11-15T19:24:42  e26f8cd073           20          2287                  7.857            90.9     30.11
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  da32228356            0         364.8                  43.14            75.6        30
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  9fa1c91f22            1         467.5                  2.227             9.8     30.12
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  1cd7a490f8            2         871.2                  2.362            15.3     30.12
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  19457f8eab            4          1584                  2.601            25.7     30.05
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  61b38163fe            6          2139                  2.901            37.4     30.04
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  88417708c2            8          2403                  3.448            46.7      30.1
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  ba908b0cae           10          2656                  3.839            55.5     30.19
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  967af4f883           12          2953                  4.128            66.7     30.08
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  3c2ba8922e           16          3308                  4.774            83.1        30
resnet50/stage2a_uint8_gpu configs/resnet50/stage2a_uint8_gpu.toml cf440f7                 NaN 2026-11-15T19:36:49  95e4d11ea5           20          3472                  5.048            89.7     30.03
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  edf4ea2cce            0         801.8                   19.9            74.6     30.01
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  68009ce141            1         935.7                  1.165             7.8     30.03
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  e8edb456ee            2          1797                  1.202              13     30.06
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  0f749941cd            4          3172                  1.351            24.3        30
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  b6708d11ac            6          4206                  1.502            34.1     30.02
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  fb11ec5693            8          4775                  1.717            42.4     30.04
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  e6a1f7c367           10          5196                  1.937            50.6     30.03
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  a8722245db           12          5511                  2.143            57.9     30.01
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  e5898810ea           16          6223                  2.593            78.5     30.01
   resnet50/stage2b_shards    configs/resnet50/stage2b_shards.toml cf440f7                 NaN 2026-11-15T19:47:11  3ee6a347de           20          6067                  2.701            80.2     30.03
```

```
mean per config (preflight_failures: also min / max / cv across repeats)
                            runs  preflight_failures  preflight_failures_min  preflight_failures_max  preflight_failures_cv  num_workers  images_per_s  cpu_core_ms_per_image  system_cpu_pct  window_s
config                                                                                                                                                                                                 
resnet50/baseline             20                 NaN                     NaN                     NaN                    NaN          7.9          1303                  10.13           49.54     30.08
resnet50/stage2a_uint8_gpu    20                 NaN                     NaN                     NaN                    NaN          7.9          2018                  7.378           49.73     30.09
resnet50/stage2b_shards       20                 NaN                     NaN                     NaN                    NaN          7.9          3783                  3.631           46.55     30.04
```
