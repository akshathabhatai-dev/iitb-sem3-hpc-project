# loader_supply: resnet50/baseline

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 18:02
- command: `uv run python -m tools.query_results --suite loader_supply --config resnet50/baseline --cols images_per_s num_workers`

```
           config  images_per_s  num_workers
resnet50/baseline         228.6            0
resnet50/baseline         247.9            1
resnet50/baseline         427.1            2
resnet50/baseline           740            4
resnet50/baseline          1008            6
resnet50/baseline          1222            8
resnet50/baseline          1406           10
resnet50/baseline          1563           12
resnet50/baseline          1742           16
resnet50/baseline          1800           20
```

```
mean per config (images_per_s: also min / max / cv across repeats)
                   runs  images_per_s  images_per_s_min  images_per_s_max  images_per_s_cv  num_workers
config                                                                                                 
resnet50/baseline    10          1038             228.6              1800           0.5799          7.9
```
