# step1_cold

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 15:33
- command: `uv run python -m tools.query_results --suite step1_cold`

```
           config  repeat  samples_per_s  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean  plateau_reached
resnet50/baseline       0          73.58        869.8          0.3794         0.6203            1.787             1770         38.68                  50        76         47.65             True
resnet50/baseline       1          68.09        940.1          0.4263         0.5733            1.654             1860         36.96                  50        72          54.5             True
resnet50/baseline       2          71.99        882.3           0.397         0.6027            1.748             1800         37.86                  50        72         49.13             True
resnet50/baseline       0          70.35        903.7          0.4038         0.5959            1.709             1830         37.68                  50        76         50.04             True
resnet50/baseline       1          64.21        947.2          0.4592         0.5405             1.56             2055         35.88                  50        72         55.71             True
resnet50/baseline       2          51.57         1136          0.5617          0.438            1.253             2205         31.71                  50        70         62.67             True
resnet50/baseline       0          71.92        860.5          0.3944         0.6052            1.747             1845         37.96                  50        76         49.79             True
resnet50/baseline       1          71.57        883.3          0.4013         0.5984            1.738             1890          37.7                  50        72         49.69             True
resnet50/baseline       2          70.82        902.6          0.4062         0.5934             1.72             1890         37.33                  50        71          49.5             True
resnet50/baseline       0          74.24        853.9          0.3738         0.6259            1.803             1815         38.61                  50        76         48.01             True
resnet50/baseline       1          72.09        888.6          0.3969         0.6027            1.751             1860         37.95                  50        72         49.24             True
resnet50/baseline       2          70.86        893.8          0.4047         0.5949            1.721             1890         37.38                  50        71         49.67             True
```

```
mean per config (samples_per_s: also min / max / cv across repeats)
                   runs  samples_per_s  samples_per_s_min  samples_per_s_max  samples_per_s_cv  step_ms_p50  data_wait_frac  gpu_span_frac  achieved_tflops  sm_clock_median  power_mean_w  power_limit_mean_w  temp_max  cpu_pct_mean
config                                                                                                                                                                                                                                
resnet50/baseline    12          69.27              51.57              74.24           0.08889        913.5          0.4171         0.5826            1.683             1892         37.14                  50        73          51.3
```
