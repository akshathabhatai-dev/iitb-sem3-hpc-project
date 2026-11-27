# Smoke gate summary

23/23 passed. Functional check only (a few steps under --force); these are NOT benchmark numbers.

| config | result | seconds | note |
|---|---|---|---|
| `configs/resnet50/baseline.toml` | pass | 30 |  |
| `configs/resnet50/final.toml` | pass | 41 |  |
| `configs/resnet50/stage1a_workers.toml` | pass | 57 |  |
| `configs/resnet50/stage1b_prefetch.toml` | pass | 56 |  |
| `configs/resnet50/stage2a_uint8_gpu.toml` | pass | 53 |  |
| `configs/resnet50/stage2b_shards.toml` | pass | 39 |  |
| `configs/resnet50/stage3a_nosync.toml` | pass | 51 |  |
| `configs/resnet50/stage3b_tf32.toml` | pass | 62 |  |
| `configs/resnet50/stage3c_bf16.toml` | pass | 47 |  |
| `configs/resnet50/stage4a_channels_last.toml` | pass | 32 |  |
| `configs/resnet50/stage4b_compile.toml` | pass | 39 |  |
| `configs/resnet50/stage4c_fused_opt.toml` | pass | 44 |  |
| `configs/resnet50/step1/s0_replay_gpu.toml` | pass | 25 |  |
| `configs/resnet50/baseline.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 32 |  |
| `configs/resnet50/baseline.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | pass | 43 |  |
| `configs/resnet50/stage1b_prefetch.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 57 |  |
| `configs/resnet50/stage1b_prefetch.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | pass | 58 |  |
| `configs/resnet50/stage2b_shards.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 42 |  |
| `configs/resnet50/stage2b_shards.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | pass | 48 |  |
| `configs/resnet50/step1/s0_replay_gpu.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 26 |  |
| `configs/resnet50/step1/s0_replay_gpu.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | pass | 30 |  |
| `converge: configs/resnet50/baseline.toml` | pass | 33 |  |
| `converge: configs/resnet50/final.toml` | pass | 65 |  |
