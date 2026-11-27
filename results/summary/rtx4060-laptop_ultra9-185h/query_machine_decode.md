# machine_decode

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-21 14:34
- command: `uv run python -m tools.query_results --machine rtx4060-laptop_ultra9-185h --suite machine_decode`

```
  variant                      stage  ms_median  ms_mean  images_per_s_per_core  mean_pixels  mean_kb git_sha
full_size                 read_bytes     0.0727   0.0905              1.105e+04    2.357e+05     49.8 16246c5
full_size                 decode_pil      1.292    1.215                  823.3    2.357e+05     49.8 16246c5
full_size         decode_torchvision     0.6816   0.7033                   1422    2.357e+05     49.8 16246c5
full_size decode+transform_float_cpu      3.517    3.491                  286.5    2.357e+05     49.8 16246c5
full_size     decode+transform_uint8      2.068    2.062                  485.1    2.357e+05     49.8 16246c5
```
