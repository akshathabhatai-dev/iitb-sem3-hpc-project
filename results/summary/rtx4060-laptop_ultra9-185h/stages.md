# Suite stages

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-14 21:17
- command: `uv run python -m analysis.tables `

| config | runs | samples/s | step p50 ms | step p95 ms | data-wait | GPU span | TFLOPS | % peak | CPU ms/sample | VRAM MiB | SM MHz | max C | throttled | previous | step x | vs baseline | run_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50/baseline | 5 | 63.8 | 1002 | 1088 | 46% | 53% | 1.55 | 26 | 159.5 | 6776 | 2055 | 71 | 56% | — | — | 1.00x | 3.3% |
| resnet50/stage1a_workers | 5 | 99.1 | 645 | 677 | 0% | 100% | 2.41 | 41 | 18.7 | 6776 | 1710 | 76 | 94% | baseline | 1.55x | 1.55x | 7.2% |
| resnet50/stage1b_prefetch | 5 | 117.0 | 545 | 551 | 0% | 100% | 2.84 | 48 | 16.4 | 6854 | 1650 | 76 | 100% | stage1a_workers | 1.18x | 1.83x | 0.7% |
