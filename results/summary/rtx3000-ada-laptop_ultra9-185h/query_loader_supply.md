# loader_supply

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 20:09
- command: `uv run python -m tools.query_results --suite loader_supply --cols num_workers images_per_s`

```
                    config  num_workers  images_per_s
         resnet50/baseline            0         293.9
         resnet50/baseline            1           272
         resnet50/baseline            2           561
         resnet50/baseline            4           988
         resnet50/baseline            6          1326
         resnet50/baseline            8          1546
         resnet50/baseline           10          1547
         resnet50/baseline           12          1885
         resnet50/baseline           16          2203
         resnet50/baseline           20          2345
resnet50/stage2a_uint8_gpu            0           382
resnet50/stage2a_uint8_gpu            1           472
resnet50/stage2a_uint8_gpu            2         922.2
resnet50/stage2a_uint8_gpu            4          1619
resnet50/stage2a_uint8_gpu            6          2088
resnet50/stage2a_uint8_gpu            8          2446
resnet50/stage2a_uint8_gpu           10          2660
resnet50/stage2a_uint8_gpu           12          2770
resnet50/stage2a_uint8_gpu           16          3332
resnet50/stage2a_uint8_gpu           20          3451
   resnet50/stage2b_shards            0         814.6
   resnet50/stage2b_shards            1         926.6
   resnet50/stage2b_shards            2          1562
   resnet50/stage2b_shards            4          2797
   resnet50/stage2b_shards            6          4085
   resnet50/stage2b_shards            8          4859
   resnet50/stage2b_shards           10          5069
   resnet50/stage2b_shards           12          5653
   resnet50/stage2b_shards           16          5636
   resnet50/stage2b_shards           20          5568
         resnet50/baseline            0         311.7
         resnet50/baseline            1         285.6
         resnet50/baseline            2         546.1
         resnet50/baseline            4         980.4
         resnet50/baseline            6          1309
         resnet50/baseline            8          1527
         resnet50/baseline           10          1724
         resnet50/baseline           12          1902
         resnet50/baseline           16          2229
         resnet50/baseline           20          2287
resnet50/stage2a_uint8_gpu            0         364.8
resnet50/stage2a_uint8_gpu            1         467.5
resnet50/stage2a_uint8_gpu            2         871.2
resnet50/stage2a_uint8_gpu            4          1584
resnet50/stage2a_uint8_gpu            6          2139
resnet50/stage2a_uint8_gpu            8          2403
resnet50/stage2a_uint8_gpu           10          2656
resnet50/stage2a_uint8_gpu           12          2953
resnet50/stage2a_uint8_gpu           16          3308
resnet50/stage2a_uint8_gpu           20          3472
   resnet50/stage2b_shards            0         801.8
   resnet50/stage2b_shards            1         935.7
   resnet50/stage2b_shards            2          1797
   resnet50/stage2b_shards            4          3172
   resnet50/stage2b_shards            6          4206
   resnet50/stage2b_shards            8          4775
   resnet50/stage2b_shards           10          5196
   resnet50/stage2b_shards           12          5511
   resnet50/stage2b_shards           16          6223
   resnet50/stage2b_shards           20          6067
```

```
mean per config (num_workers: also min / max / cv across repeats)
                            runs  num_workers  num_workers_min  num_workers_max  num_workers_cv  images_per_s
config                                                                                                       
resnet50/baseline             20          7.9                0               20          0.8182          1303
resnet50/stage2a_uint8_gpu    20          7.9                0               20          0.8182          2018
resnet50/stage2b_shards       20          7.9                0               20          0.8182          3783
```
