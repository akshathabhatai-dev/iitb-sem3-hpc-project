# resnet50/stage3a_nosync vs the stage before it

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 13:22
- command: `uv run python -m analysis.tables --stage resnet50/stage3a_nosync`

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3a_nosync` 142.1 (5 runs, cv 3.7%)
- previous:   `resnet50/stage2b_shards` 117.5 (5 runs, cv 0.1%)
- **step x 1.21** (+21.0%): measurable
- vs baseline: x 1.78
