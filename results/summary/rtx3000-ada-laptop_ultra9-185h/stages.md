# Suite stages

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 14:33
- command: `uv run python -m analysis.tables --machine rtx3000-ada-laptop_ultra9-185h`

| config | runs | samples/s | step p50 ms | step p95 ms | data-wait | GPU span | TFLOPS | % peak | CPU ms/sample | VRAM MiB | SM MHz | max C | throttled | previous | step x | vs baseline | run_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50/baseline | 5 | 79.7 | 802 | 848 | 27% | 73% | 1.94 | 22 | 107.2 | 6776 | 1620 | 67 | 69% | — | — | 1.00x | 2.9% |
| resnet50/stage1a_workers | 5 | 113.3 | 565 | 568 | 0% | 100% | 2.75 | 31 | 13.0 | 6776 | 1785 | 70 | 71% | baseline | 1.42x | 1.42x | 1.0% |
| resnet50/stage1b_prefetch | 5 | 117.9 | 543 | 546 | 0% | 100% | 2.86 | 32 | 13.9 | 6854 | 1815 | 70 | 70% | stage1a_workers | 1.04x | 1.48x | 0.1% |
| resnet50/stage2a_uint8_gpu | 5 | 117.6 | 544 | 547 | 0% | 100% | 2.86 | 32 | 11.4 | 6874 | 1800 | 69 | 69% | stage1b_prefetch | 1.00x | 1.48x | 0.3% |
| resnet50/stage2b_shards | 5 | 117.5 | 545 | 547 | 0% | 100% | 2.85 | 32 | 10.2 | 6874 | 1770 | 71 | 71% | stage2a_uint8_gpu | 1.00x | 1.47x | 0.1% |
| resnet50/stage3a_nosync | 5 | 142.1 | 449 | 505 | 0% | 100% | 3.45 | 39 | 1.9 | 6566 | 1605 | 70 | 99% | stage2b_shards | 1.21x | 1.78x | 3.7% |
| resnet50/stage3b_tf32 | 5 | 179.0 | 350 | 404 | 0% | 100% | 4.35 | 20 | 1.9 | 6474 | 1470 | 67 | 97% | stage3a_nosync | 1.26x | 2.25x | 2.2% |
| resnet50/stage3c_bf16 | 5 | 338.9 | 188 | 198 | 0% | 100% | 8.23 | 19 | 2.4 | 3520 | 1545 | 67 | 100% | stage3b_tf32 | 1.89x | 4.25x | 0.6% |
| resnet50/stage4a_channels_last | 5 | 413.4 | 153 | 163 | 0% | 100% | 10.04 | 23 | 2.1 | 3552 | 1560 | 65 | 100% | stage3c_bf16 | 1.22x | 5.19x | 0.3% |
| resnet50/stage4b_compile | 5 | 428.2 | 152 | 154 | 0% | 100% | 10.40 | 24 | 2.0 | 3940 | 1770 | 65 | 91% | stage4a_channels_last | 1.04x | 5.37x | 0.9% |
| resnet50/stage4c_fused_opt | 5 | 434.6 | 144 | 154 | 0% | 100% | 10.55 | 24 | 2.0 | 3930 | 1830 | 67 | 92% | stage4b_compile | 1.01x | 5.45x | 0.1% |
