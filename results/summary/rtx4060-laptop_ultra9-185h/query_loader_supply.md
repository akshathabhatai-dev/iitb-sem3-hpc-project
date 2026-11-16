# loader_supply

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 20:12
- command: `uv run python -m tools.query_results --suite loader_supply --cols num_workers images_per_s`

```
                    config  num_workers  images_per_s
         resnet50/baseline            0         228.6
         resnet50/baseline            1         247.9
         resnet50/baseline            2         427.1
         resnet50/baseline            4           740
         resnet50/baseline            6          1008
         resnet50/baseline            8          1222
         resnet50/baseline           10          1406
         resnet50/baseline           12          1563
         resnet50/baseline           16          1742
         resnet50/baseline           20          1800
resnet50/stage2a_uint8_gpu            0         274.8
resnet50/stage2a_uint8_gpu            1         385.2
resnet50/stage2a_uint8_gpu            2         686.7
resnet50/stage2a_uint8_gpu            4          1410
resnet50/stage2a_uint8_gpu            6          1747
resnet50/stage2a_uint8_gpu            8          2103
resnet50/stage2a_uint8_gpu           10          2367
resnet50/stage2a_uint8_gpu           12          2630
resnet50/stage2a_uint8_gpu           16          2740
resnet50/stage2a_uint8_gpu           20          2813
   resnet50/stage2b_shards            0         702.9
   resnet50/stage2b_shards            1         851.3
   resnet50/stage2b_shards            2          1653
   resnet50/stage2b_shards            4          3115
   resnet50/stage2b_shards            6          3989
   resnet50/stage2b_shards            8          4608
   resnet50/stage2b_shards           10          5102
   resnet50/stage2b_shards           12          5192
   resnet50/stage2b_shards           16          5932
   resnet50/stage2b_shards           20          5894
```

```
mean per config (num_workers: also min / max / cv across repeats)
                            runs  num_workers  num_workers_min  num_workers_max  num_workers_cv  images_per_s
config                                                                                                       
resnet50/baseline             10          7.9                0               20          0.8406          1038
resnet50/stage2a_uint8_gpu    10          7.9                0               20          0.8406          1716
resnet50/stage2b_shards       10          7.9                0               20          0.8406          3704
```
