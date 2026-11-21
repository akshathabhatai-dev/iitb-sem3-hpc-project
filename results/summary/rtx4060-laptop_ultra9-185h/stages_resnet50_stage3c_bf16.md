# resnet50/stage3c_bf16 vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-18 14:48
- command: `uv run python -m analysis.tables --stage resnet50/stage3c_bf16`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3c_bf16` 274.9 (5 runs, cv 0.2%)
- previous:   `resnet50/stage3b_tf32` 157.0 (5 runs, cv 0.4%)
- **step x 1.75** (+75.1%): measurable
- vs baseline: x 4.31
