# Suite stages

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-21 14:33
- command: `uv run python -m analysis.tables --machine rtx4060-laptop_ultra9-185h`

| config | runs | samples/s | step p50 ms | step p95 ms | data-wait | GPU span | TFLOPS | % peak | CPU ms/sample | VRAM MiB | SM MHz | max C | throttled | previous | step x | vs baseline | run_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50/baseline | 5 | 63.8 | 1002 | 1088 | 46% | 53% | 1.55 | 26 | 159.5 | 6776 | 2055 | 71 | 56% | — | — | 1.00x | 3.3% |
| resnet50/stage1a_workers | 5 | 99.1 | 645 | 677 | 0% | 100% | 2.41 | 41 | 18.7 | 6776 | 1710 | 76 | 94% | baseline | 1.55x | 1.55x | 7.2% |
| resnet50/stage1b_prefetch | 5 | 117.0 | 545 | 551 | 0% | 100% | 2.84 | 48 | 16.4 | 6854 | 1650 | 76 | 100% | stage1a_workers | 1.18x | 1.83x | 0.7% |
| resnet50/stage2a_uint8_gpu | 5 | 117.8 | 544 | 546 | 0% | 100% | 2.86 | 49 | 11.5 | 6874 | 1680 | 75 | 100% | stage1b_prefetch | 1.01x | 1.85x | 0.2% |
| resnet50/stage2b_shards | 5 | 117.8 | 543 | 546 | 0% | 100% | 2.86 | 49 | 10.4 | 6874 | 1680 | 75 | 100% | stage2a_uint8_gpu | 1.00x | 1.85x | 0.1% |
| resnet50/stage3a_nosync | 5 | 129.7 | 493 | 502 | 0% | 100% | 3.15 | 54 | 2.0 | 6454 | 1695 | 71 | 100% | stage2b_shards | 1.10x | 2.03x | 0.5% |
| resnet50/stage3b_tf32 | 5 | 157.0 | 408 | 418 | 0% | 100% | 3.81 | 33 | 2.0 | 6638 | 1740 | 74 | 100% | stage3a_nosync | 1.21x | 2.46x | 0.4% |
| resnet50/stage3c_bf16 | 5 | 274.9 | 236 | 240 | 0% | 100% | 6.68 | 28 | 1.8 | 3534 | 1740 | 74 | 100% | stage3b_tf32 | 1.75x | 4.31x | 0.2% |
| resnet50/stage4a_channels_last | 5 | 328.4 | 194 | 205 | 0% | 100% | 7.98 | 33 | 2.2 | 3550 | 1740 | 73 | 100% | stage3c_bf16 | 1.19x | 5.15x | 0.9% |
| resnet50/stage4b_compile | 5 | 352.4 | 179 | 190 | 0% | 100% | 8.56 | 36 | 1.9 | 3940 | 1770 | 73 | 100% | stage4a_channels_last | 1.07x | 5.52x | 1.0% |
| resnet50/stage4c_fused_opt | 5 | 358.0 | 175 | 191 | 0% | 100% | 8.69 | 36 | 1.7 | 3926 | 1770 | 73 | 100% | stage4b_compile | 1.02x | 5.61x | 0.2% |
