# Suite step2_cold

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 16:31
- command: `uv run python -m analysis.tables --suite step2_cold`

| config | runs | samples/s | step p50 ms | step p95 ms | data-wait | GPU span | TFLOPS | % peak | CPU ms/sample | VRAM MiB | SM MHz | max C | throttled | previous | step x | run_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50/stage2b_shards | 3 | 117.3 | 545 | 549 | 0% | 100% | 2.85 | 49 | 12.0 | 6874 | 1680 | 75 | 100% | stage2a_uint8_gpu | 1.00x | 0.1% |
| resnet50/stage2a_uint8_gpu | 3 | 117.8 | 543 | 546 | 0% | 100% | 2.86 | 49 | 11.0 | 6874 | 1680 | 74 | 100% | — | — | 0.2% |
