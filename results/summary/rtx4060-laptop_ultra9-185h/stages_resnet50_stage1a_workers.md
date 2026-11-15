# resnet50/stage1a_workers vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 11:41
- command: `uv run python -m analysis.tables --stage resnet50/stage1a_workers`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1a_workers` 99.1 (5 runs, cv 7.2%)
- previous:   `resnet50/baseline` 63.8 (5 runs, cv 3.3%)
- **step x 1.55** (+55.3%): measurable
- vs baseline: x 1.55
