# Smoke gate summary

23/47 passed. Functional check only (a few steps under --force); these are NOT benchmark numbers.

| config | result | seconds | note |
|---|---|---|---|
| `configs/resnet50/baseline.toml` | pass | 76 |  |
| `configs/resnet50/final.toml` | FAIL | 48 | exit 1: Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo" |
| `configs/resnet50/stage1a_workers.toml` | pass | 51 |  |
| `configs/resnet50/stage1b_prefetch.toml` | pass | 51 |  |
| `configs/resnet50/stage2a_uint8_gpu.toml` | pass | 51 |  |
| `configs/resnet50/stage2b_shards.toml` | pass | 29 |  |
| `configs/resnet50/stage3a_nosync.toml` | pass | 35 |  |
| `configs/resnet50/stage3b_tf32.toml` | pass | 34 |  |
| `configs/resnet50/stage3c_bf16.toml` | pass | 37 |  |
| `configs/resnet50/stage4a_channels_last.toml` | pass | 35 |  |
| `configs/resnet50/stage4b_compile.toml` | FAIL | 38 | exit 1: Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo" |
| `configs/resnet50/stage4c_fused_opt.toml` | FAIL | 37 | exit 1: Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo" |
| `configs/resnet50/step1/d0_naive_1thread.toml` | pass | 21 |  |
| `configs/resnet50/step1/r0_naive.toml` | pass | 21 |  |
| `configs/resnet50/step1/s0_replay_gpu.toml` | pass | 19 |  |
| `configs/resnet50/step1/s0_synthetic_gpu.toml` | pass | 23 |  |
| `configs/resnet50/step1/s1_replay_cpu.toml` | pass | 25 |  |
| `configs/resnet50/step1/s1_synthetic_cpu_pageable.toml` | pass | 19 |  |
| `configs/resnet50/step1/s1_synthetic_cpu_pinned.toml` | pass | 24 |  |
| `configs/bert/baseline.toml` | FAIL | 10 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/final.toml` | FAIL | 10 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage2a_pretokenized.toml` | FAIL | 9 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage3a_nosync.toml` | FAIL | 9 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage3b_tf32.toml` | FAIL | 9 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage3c_bf16.toml` | FAIL | 9 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage4a_sdpa.toml` | FAIL | 9 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage4b_compile.toml` | FAIL | 10 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage4c_fused_opt.toml` | FAIL | 10 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage5a_dynamic_pad.toml` | FAIL | 10 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/stage5b_buckets.toml` | FAIL | 10 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/step1/b0_naive.toml` | FAIL | 9 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/step1/s0_replay_gpu.toml` | FAIL | 9 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/step1/s0_synthetic_gpu.toml` | pass | 28 |  |
| `configs/bert/step1/s1_replay_cpu.toml` | FAIL | 21 | exit 1: ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.) |
| `configs/bert/step1/s1_synthetic_cpu_pageable.toml` | pass | 35 |  |
| `configs/resnet50/baseline.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 55 |  |
| `configs/resnet50/baseline.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | FAIL | 79 | exit 1: Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo" |
| `configs/resnet50/stage1b_prefetch.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 107 |  |
| `configs/resnet50/stage1b_prefetch.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | FAIL | 135 | exit 1: Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo" |
| `configs/resnet50/stage2b_shards.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 59 |  |
| `configs/resnet50/stage2b_shards.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | FAIL | 84 | exit 1: Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo" |
| `configs/resnet50/step1/s0_replay_gpu.toml + configs/resnet50/stage4a_channels_last.toml[compute]` | pass | 51 |  |
| `configs/resnet50/step1/s0_replay_gpu.toml + configs/resnet50/stage4c_fused_opt.toml[compute]` | FAIL | 76 | exit 1: Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo" |
| `converge: configs/resnet50/baseline.toml` | pass | 47 |  |
| `converge: configs/resnet50/final.toml` | FAIL | 64 | blocked this file.

Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo"

 |
| `converge: configs/bert/baseline.toml` | FAIL | 20 | >
    raise ImportError(
ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.)
 |
| `converge: configs/bert/final.toml` | FAIL | 22 | >
    raise ImportError(
ImportError: The pyarrow installation is not built with support for 'dataset' (DLL load failed while importing _dataset: An Application Control policy has blocked this file.)
 |
