# resnet50/stage3b_tf32 vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-17 22:22
- command: `uv run python -m analysis.tables --stage resnet50/stage3b_tf32`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- previous:   `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- **step x 1.21** (+21.0%): measurable
- vs baseline: x 2.46
