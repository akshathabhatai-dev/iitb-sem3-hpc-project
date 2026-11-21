# stages: resnet50/

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 16:54
- command: `uv run python -m tools.query_results --suite stages --config resnet50/ --cols mem_clock_median pre_mem_clock samples_per_s sm_clock_median cpu_pct_mean run_id`

```
                    config  repeat  mem_clock_median  pre_mem_clock  samples_per_s  sm_clock_median  cpu_pct_mean                               run_id  plateau_reached
         resnet50/baseline       0              5471           7001          79.71             1455          40.1          baseline-r0-20261110-105555             True
         resnet50/baseline       1              5471           7001          80.87             1680         41.38          baseline-r1-20261110-105838             True
         resnet50/baseline       2              5471           7001          77.85             1365          39.4          baseline-r2-20261110-110431             True
         resnet50/baseline       3              5471           7001          80.97             1680         42.21          baseline-r3-20261110-110651             True
         resnet50/baseline       4              5471           7001          75.58             1620         51.79          baseline-r4-20261110-110907             True
  resnet50/stage1a_workers       0              5471           7001          110.9             1710         8.549   stage1a_workers-r0-20261110-172622             True
  resnet50/stage1a_workers       1              5471           7001          113.4             1800         8.944   stage1a_workers-r1-20261110-172850             True
  resnet50/stage1a_workers       2              5471           7001          113.4             1785         8.827   stage1a_workers-r2-20261110-173111             True
  resnet50/stage1a_workers       3              5471           7001          113.3             1785         8.841   stage1a_workers-r3-20261110-173332             True
  resnet50/stage1a_workers       4              5471           7001          113.3             1800         9.066   stage1a_workers-r4-20261110-173558             True
 resnet50/stage1b_prefetch       0              5471           7001          117.8             1815          11.1  stage1b_prefetch-r0-20261114-131229             True
 resnet50/stage1b_prefetch       1              5471           7001          41.88             1770         13.71  stage1b_prefetch-r1-20261114-131503             True
 resnet50/stage1b_prefetch       2              5471           7001            118             1800         11.08  stage1b_prefetch-r2-20261114-131904             True
 resnet50/stage1b_prefetch       3              5471           7001          117.8             1770         11.24  stage1b_prefetch-r3-20261114-132130             True
 resnet50/stage1b_prefetch       4              5471           7001          32.12             1770         14.19  stage1b_prefetch-r4-20261114-132359             True
resnet50/stage2a_uint8_gpu       0              5471           7001          117.8             1800         10.99 stage2a_uint8_gpu-r0-20261115-121901             True
resnet50/stage2a_uint8_gpu       1              5471           7001          116.9             1770         19.89 stage2a_uint8_gpu-r1-20261115-122128             True
resnet50/stage2a_uint8_gpu       2              5471           7001          117.6             1785          10.4 stage2a_uint8_gpu-r2-20261115-122401             True
resnet50/stage2a_uint8_gpu       3              5471           7001          117.6             1815          10.2 stage2a_uint8_gpu-r3-20261115-122629             True
resnet50/stage2a_uint8_gpu       4              5471           7001          117.7             1800         10.61 stage2a_uint8_gpu-r4-20261115-122913             True
   resnet50/stage2b_shards       0              5471           7001          117.8             1800         9.108    stage2b_shards-r0-20261115-124557             True
   resnet50/stage2b_shards       1              5471           7001          117.5             1785         10.78    stage2b_shards-r1-20261115-124804             True
   resnet50/stage2b_shards       2              5471           7001          117.4             1770         9.919    stage2b_shards-r2-20261115-125029             True
   resnet50/stage2b_shards       3              5471           7001          117.5             1770         8.799    stage2b_shards-r3-20261115-125237             True
   resnet50/stage2b_shards       4              5471           7001          117.4             1770         11.93    stage2b_shards-r4-20261115-125443             True
   resnet50/stage3a_nosync       0              7001           7001          144.5             1590         4.112    stage3a_nosync-r0-20261115-130319             True
   resnet50/stage3a_nosync       1              7001           7001          142.1             1605         5.324    stage3a_nosync-r1-20261115-130535             True
   resnet50/stage3a_nosync       2              5471           7001          131.4             1755         4.107    stage3a_nosync-r2-20261115-130752             True
   resnet50/stage3a_nosync       3              7001           7001          138.7             1635         4.256    stage3a_nosync-r3-20261115-131006             True
   resnet50/stage3a_nosync       4              7001           7001          142.9             1545         4.295    stage3a_nosync-r4-20261115-131221             True
```

```
mean per config (mem_clock_median: also min / max / cv across repeats)
                            runs  mem_clock_median  mem_clock_median_min  mem_clock_median_max  mem_clock_median_cv  pre_mem_clock  samples_per_s  sm_clock_median  cpu_pct_mean
config                                                                                                                                                                          
resnet50/baseline              5              5471                  5471                  5471                    0           7001             79             1560         42.98
resnet50/stage1a_workers       5              5471                  5471                  5471                    0           7001          112.9             1776         8.846
resnet50/stage1b_prefetch      5              5471                  5471                  5471                    0           7001          85.51             1785         12.26
resnet50/stage2a_uint8_gpu     5              5471                  5471                  5471                    0           7001          117.5             1794         12.42
resnet50/stage2b_shards        5              5471                  5471                  5471                    0           7001          117.5             1779         10.11
resnet50/stage3a_nosync        5              6695                  5471                  7001               0.1022           7001          139.9             1626         4.419
```
