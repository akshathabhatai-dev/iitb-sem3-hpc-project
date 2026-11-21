# stages: stage4c

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 17:54
- command: `uv run python -m tools.query_results --suite stages --config stage4c --cols torch cuda_runtime cudnn triton driver gpu run.lr run.label_smoothing run.pretrained bench.window_s bench.warmup_min_s`

```
                    config  repeat        torch  cuda_runtime  cudnn triton  driver                                gpu  run.lr  run.label_smoothing  run.pretrained  bench.window_s  bench.warmup_min_s  plateau_reached
resnet50/stage4c_fused_opt       0 2.14.1+cu130            13  92400  3.8.0   581.3 NVIDIA GeForce RTX 4060 Laptop GPU    0.02                  0.1            True              60                  45             True
resnet50/stage4c_fused_opt       1 2.14.1+cu130            13  92400  3.8.0   581.3 NVIDIA GeForce RTX 4060 Laptop GPU    0.02                  0.1            True              60                  45             True
resnet50/stage4c_fused_opt       2 2.14.1+cu130            13  92400  3.8.0   581.3 NVIDIA GeForce RTX 4060 Laptop GPU    0.02                  0.1            True              60                  45             True
resnet50/stage4c_fused_opt       3 2.14.1+cu130            13  92400  3.8.0   581.3 NVIDIA GeForce RTX 4060 Laptop GPU    0.02                  0.1            True              60                  45             True
resnet50/stage4c_fused_opt       4 2.14.1+cu130            13  92400  3.8.0   581.3 NVIDIA GeForce RTX 4060 Laptop GPU    0.02                  0.1            True              60                  45             True
```

```
mean per config (cuda_runtime: also min / max / cv across repeats)
                            runs  cuda_runtime  cuda_runtime_min  cuda_runtime_max  cuda_runtime_cv    cudnn  driver  run.lr  run.label_smoothing  run.pretrained  bench.window_s  bench.warmup_min_s
config                                                                                                                                                                                               
resnet50/stage4c_fused_opt     5            13                13                13                0 9.24e+04   581.3    0.02                  0.1               1              60                  45
```
