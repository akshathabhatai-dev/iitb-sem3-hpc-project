# resnet50/stage1b_prefetch vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 11:44
- command: `uv run python -m analysis.tables --stage resnet50/stage1b_prefetch`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1b_prefetch` 117.0 (5 runs, cv 0.7%)
- previous:   `resnet50/stage1a_workers` 99.1 (5 runs, cv 7.2%)
- **step x 1.18** (+18.1%): measurable
- vs baseline: x 1.83
