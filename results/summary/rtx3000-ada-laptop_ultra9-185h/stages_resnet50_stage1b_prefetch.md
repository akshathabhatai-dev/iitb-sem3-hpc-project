# resnet50/stage1b_prefetch vs the stage before it

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-21 09:34
- command: `uv run python -m analysis.tables --stage resnet50/stage1b_prefetch`

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage1b_prefetch` 117.9 (5 runs, cv 0.1%)
- previous:   `resnet50/stage1a_workers` 113.3 (5 runs, cv 1.0%)
- **step x 1.04** (+4.0%): measurable
- vs baseline: x 1.48
