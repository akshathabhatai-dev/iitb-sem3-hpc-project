# resnet50/stage4b_compile vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 11:47
- command: `uv run python -m analysis.tables --stage resnet50/stage4b_compile`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- previous:   `resnet50/stage4a_channels_last` 328.4 (5 runs, cv 0.9%)
- **step x 1.07** (+7.3%): measurable
- vs baseline: x 5.52
