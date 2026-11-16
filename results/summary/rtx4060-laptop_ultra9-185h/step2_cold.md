# Suite step2_cold

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 20:27
- command: `uv run python -m analysis.tables --suite step2_cold`

| config | runs | samples/s | step p50 ms | step p95 ms | data-wait | GPU span | TFLOPS | % peak | CPU ms/sample | VRAM MiB | SM MHz | max C | throttled | run_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50/stage2b_shards | 3 | 117.3 | 545 | 549 | 0% | 100% | 2.85 | 49 | 12.0 | 6874 | 1680 | 75 | 100% | 0.1% |
