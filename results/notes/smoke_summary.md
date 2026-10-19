# Smoke gate summary

54/54 passed. Functional check only (a few steps under --force); these are NOT benchmark numbers.

| config | result | seconds | note |
|---|---|---|---|
| `configs/resnet50/base.toml` | pass | 28 |  |
| `configs/resnet50/baseline.toml` | pass | 29 |  |
| `configs/resnet50/c1_runtime.toml` | pass | 49 |  |
| `configs/resnet50/c2_tf32.toml` | pass | 42 |  |
| `configs/resnet50/c3_bf16.toml` | pass | 43 |  |
| `configs/resnet50/c4_channels_last.toml` | pass | 41 |  |
| `configs/resnet50/c5_compile.toml` | pass | 53 |  |
| `configs/resnet50/c6_fused_opt.toml` | pass | 52 |  |
| `configs/resnet50/d0_naive_1thread.toml` | pass | 29 |  |
| `configs/resnet50/final.toml` | pass | 49 |  |
| `configs/resnet50/loader.toml` | pass | 37 |  |
| `configs/resnet50/r0_naive.toml` | pass | 28 |  |
| `configs/resnet50/r1_workers.toml` | pass | 70 |  |
| `configs/resnet50/r2_pinned_prefetch.toml` | pass | 72 |  |
| `configs/resnet50/r3_uint8_gpu.toml` | pass | 64 |  |
| `configs/resnet50/r4_shards.toml` | pass | 37 |  |
| `configs/resnet50/s0_replay_gpu.toml` | pass | 31 |  |
| `configs/resnet50/s0_synthetic_gpu.toml` | pass | 24 |  |
| `configs/resnet50/s1_replay_cpu.toml` | pass | 32 |  |
| `configs/resnet50/s1_synthetic_cpu_pageable.toml` | pass | 31 |  |
| `configs/resnet50/s1_synthetic_cpu_pinned.toml` | pass | 24 |  |
| `configs/bert/b0_naive.toml` | pass | 29 |  |
| `configs/bert/b1_pretokenized.toml` | pass | 42 |  |
| `configs/bert/b2_dynamic_pad.toml` | pass | 33 |  |
| `configs/bert/b3_buckets.toml` | pass | 33 |  |
| `configs/bert/base.toml` | pass | 31 |  |
| `configs/bert/baseline.toml` | pass | 32 |  |
| `configs/bert/bc1_nosync.toml` | pass | 34 |  |
| `configs/bert/bc2_tf32.toml` | pass | 28 |  |
| `configs/bert/bc3_bf16.toml` | pass | 31 |  |
| `configs/bert/bc4_sdpa.toml` | pass | 30 |  |
| `configs/bert/bc5_compile.toml` | pass | 76 |  |
| `configs/bert/bc6_fused.toml` | pass | 30 |  |
| `configs/bert/final.toml` | pass | 118 |  |
| `configs/bert/loader.toml` | pass | 30 |  |
| `configs/bert/s0_replay_gpu.toml` | pass | 27 |  |
| `configs/bert/s0_synthetic_gpu.toml` | pass | 31 |  |
| `configs/bert/s1_replay_cpu.toml` | pass | 28 |  |
| `configs/bert/s1_synthetic_cpu_pageable.toml` | pass | 26 |  |
| `configs/resnet50/r0_naive.toml + configs/resnet50/overlays/compute_fp32_naive.toml` | pass | 29 |  |
| `configs/resnet50/r0_naive.toml + configs/resnet50/overlays/compute_bf16_nhwc.toml` | pass | 42 |  |
| `configs/resnet50/r0_naive.toml + configs/resnet50/overlays/compute_compiled.toml` | pass | 40 |  |
| `configs/resnet50/r2_pinned_prefetch.toml + configs/resnet50/overlays/compute_fp32_naive.toml` | pass | 72 |  |
| `configs/resnet50/r2_pinned_prefetch.toml + configs/resnet50/overlays/compute_bf16_nhwc.toml` | pass | 80 |  |
| `configs/resnet50/r2_pinned_prefetch.toml + configs/resnet50/overlays/compute_compiled.toml` | pass | 82 |  |
| `configs/resnet50/loader.toml + configs/resnet50/overlays/compute_fp32_naive.toml` | pass | 40 |  |
| `configs/resnet50/loader.toml + configs/resnet50/overlays/compute_bf16_nhwc.toml` | pass | 43 |  |
| `configs/resnet50/loader.toml + configs/resnet50/overlays/compute_compiled.toml` | pass | 46 |  |
| `converge: configs/resnet50/baseline.toml` | pass | 36 |  |
| `converge: configs/resnet50/final.toml` | pass | 96 |  |
| `converge: configs/bert/baseline.toml` | pass | 31 |  |
| `converge: configs/bert/final.toml` | pass | 57 |  |
|---|---|---|---|
| `configs/resnet50/s0_replay_gpu.toml + configs/resnet50/overlays/compute_bf16_nhwc.toml` | pass | 35 |  |
| `configs/resnet50/s0_replay_gpu.toml + configs/resnet50/overlays/compute_compiled.toml` | pass | 40 |  |
