# resnet50/stage3c_bf16 vs the stage before it

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 18:28
- command: `uv run python -m analysis.tables --stage resnet50/stage3c_bf16`

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3c_bf16` 338.9 (5 runs, cv 0.6%)
- previous:   `resnet50/stage3b_tf32` 179.0 (5 runs, cv 2.2%)
- **step x 1.89** (+89.4%): measurable
- vs baseline: x 4.25
