# build_shards

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-21 15:23
- command: `uv run python -m tools.query_results --suite build_shards`

```
split  images  seconds  images_per_s  src_gib  dst_gib  short_side  quality  shards  workers
train   75750    998.4         75.87    3.578    1.667         256       90      76        8
 test   25250    693.4         36.42    1.187   0.5557         256       90      26        8
```
