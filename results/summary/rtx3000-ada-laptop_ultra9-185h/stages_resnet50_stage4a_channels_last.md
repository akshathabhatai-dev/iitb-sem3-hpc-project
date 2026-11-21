# resnet50/stage4a_channels_last vs the stage before it

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-17 06:02
- command: `uv run python -m analysis.tables --stage resnet50/stage4a_channels_last`

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4a_channels_last` 413.4 (5 runs, cv 0.3%)
- previous:   `resnet50/stage3c_bf16` 338.9 (5 runs, cv 0.6%)
- **step x 1.22** (+22.0%): measurable
- vs baseline: x 5.19
