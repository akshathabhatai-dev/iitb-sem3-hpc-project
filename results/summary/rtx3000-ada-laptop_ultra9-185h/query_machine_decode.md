# machine_decode

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 14:34
- command: `uv run python -m tools.query_results --machine rtx3000-ada-laptop_ultra9-185h --suite machine_decode`

```
  variant                      stage  ms_median  ms_mean  images_per_s_per_core  mean_pixels  mean_kb   git_sha
full_size                 read_bytes    0.09125  0.09341              1.071e+04    2.357e+05     49.8 no-commit
full_size                 decode_pil      1.317    1.213                  824.3    2.357e+05     49.8 no-commit
full_size         decode_torchvision     0.6498     0.67                   1492    2.357e+05     49.8 no-commit
full_size decode+transform_float_cpu      3.248    3.239                  308.8    2.357e+05     49.8 no-commit
full_size     decode+transform_uint8      1.988    1.895                  527.7    2.357e+05     49.8 no-commit
```
