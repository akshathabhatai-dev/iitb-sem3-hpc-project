# stages: resnet50/stage4c

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 14:33
- command: `uv run python -m tools.query_results --machine rtx3000-ada-laptop_ultra9-185h --suite stages --config resnet50/stage4c --cols gpu torch cuda_runtime cudnn driver power_mode cpu_pct_mean peak_mem_reserved_mib`

```
                    config  repeat                                       gpu        torch  cuda_runtime  cudnn  driver       power_mode  cpu_pct_mean  peak_mem_reserved_mib  plateau_reached
resnet50/stage4c_fused_opt       0 NVIDIA RTX 3000 Ada Generation Laptop GPU 2.14.1+cu130            13  92400     596 best_performance          7.75                   3930             True
resnet50/stage4c_fused_opt       1 NVIDIA RTX 3000 Ada Generation Laptop GPU 2.14.1+cu130            13  92400     596 best_performance         8.474                   3930             True
resnet50/stage4c_fused_opt       2 NVIDIA RTX 3000 Ada Generation Laptop GPU 2.14.1+cu130            13  92400     596 best_performance         7.919                   3930             True
resnet50/stage4c_fused_opt       3 NVIDIA RTX 3000 Ada Generation Laptop GPU 2.14.1+cu130            13  92400     596 best_performance          7.96                   3930             True
resnet50/stage4c_fused_opt       4 NVIDIA RTX 3000 Ada Generation Laptop GPU 2.14.1+cu130            13  92400     596 best_performance          7.96                   3928             True
```

```
mean per config (cuda_runtime: also min / max / cv across repeats)
                            runs  cuda_runtime  cuda_runtime_min  cuda_runtime_max  cuda_runtime_cv    cudnn  driver  cpu_pct_mean  peak_mem_reserved_mib
config                                                                                                                                                   
resnet50/stage4c_fused_opt     5            13                13                13                0 9.24e+04     596         8.013                   3930
```
