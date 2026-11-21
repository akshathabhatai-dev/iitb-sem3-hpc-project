# resnet50/stage4b_compile vs the stage before it

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-17 05:47
- command: `uv run python -m analysis.tables --stage resnet50/stage4b_compile`

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4b_compile` 428.2 (5 runs, cv 0.9%)
- previous:   `resnet50/stage4a_channels_last` 413.4 (5 runs, cv 0.3%)
- **step x 1.04** (+3.6%): measurable
- vs baseline: x 5.37
