# Smoke gate summary

36/36 passed. Functional check only (a few steps under --force); these are NOT benchmark numbers.

| config | result | seconds | note |
|---|---|---|---|
| `configs/resnet50/baseline.toml` | pass | 25 |  |
| `configs/resnet50/final.toml` | pass | 180 |  |
| `configs/resnet50/stage1a_workers.toml` | pass | 57 |  |
| `configs/resnet50/stage1b_prefetch.toml` | pass | 51 |  |
| `configs/resnet50/stage2a_uint8_gpu.toml` | pass | 56 |  |
| `configs/resnet50/stage2b_shards.toml` | pass | 26 |  |
| `configs/resnet50/stage3a_nosync.toml` | pass | 39 |  |
| `configs/resnet50/stage3b_tf32.toml` | pass | 50 |  |
| `configs/resnet50/stage3c_bf16.toml` | pass | 51 |  |
| `configs/resnet50/stage4a_channels_last.toml` | pass | 43 |  |
| `configs/resnet50/stage4b_compile.toml` | pass | 41 |  |
| `configs/resnet50/stage4c_fused_opt.toml` | pass | 43 |  |
| `configs/resnet50/step1/s0_replay_gpu.toml` | pass | 20 |  |
| `configs/bert/baseline.toml` | pass | 26 |  |
| `configs/bert/final.toml` | pass | 116 |  |
| `configs/bert/stage2a_pretokenized.toml` | pass | 26 |  |
| `configs/bert/stage3a_nosync.toml` | pass | 22 |  |
| `configs/bert/stage3b_tf32.toml` | pass | 19 |  |
| `configs/bert/stage3c_bf16.toml` | pass | 21 |  |
| `configs/bert/stage4a_sdpa.toml` | pass | 20 |  |
| `configs/bert/stage4b_compile.toml` | pass | 65 |  |
| `configs/bert/stage4c_fused_opt.toml` | pass | 24 |  |
| `configs/bert/stage5a_dynamic_pad.toml` | pass | 58 |  |
| `configs/bert/stage5b_buckets.toml` | pass | 30 |  |
| `configs/resnet50/baseline.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 32 |  |
| `configs/resnet50/baseline.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | pass | 33 |  |
| `configs/resnet50/stage1b_prefetch.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 63 |  |
| `configs/resnet50/stage1b_prefetch.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | pass | 69 |  |
| `configs/resnet50/stage2b_shards.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 39 |  |
| `configs/resnet50/stage2b_shards.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | pass | 47 |  |
| `configs/resnet50/step1/s0_replay_gpu.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 32 |  |
| `configs/resnet50/step1/s0_replay_gpu.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | pass | 40 |  |
| `converge: configs/resnet50/baseline.toml` | pass | 42 |  |
| `converge: configs/resnet50/final.toml` | pass | 100 |  |
| `converge: configs/bert/baseline.toml` | pass | 23 |  |
| `converge: configs/bert/final.toml` | pass | 47 |  |
