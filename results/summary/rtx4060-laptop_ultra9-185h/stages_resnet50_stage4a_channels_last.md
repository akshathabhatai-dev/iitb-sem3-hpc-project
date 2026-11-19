# resnet50/stage4a_channels_last vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 00:06
- command: `uv run python -m analysis.tables --stage resnet50/stage4a_channels_last`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- previous:   `resnet50/stage3c_bf16` 274.9 (5 runs, cv 0.2%)
- **step x 1.19** (+19.5%): measurable
- vs baseline: x 5.15
