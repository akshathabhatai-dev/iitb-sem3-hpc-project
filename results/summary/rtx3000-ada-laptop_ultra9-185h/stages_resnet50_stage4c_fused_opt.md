# resnet50/stage4c_fused_opt vs the stage before it

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-17 06:00
- command: `uv run python -m analysis.tables --stage resnet50/stage4c_fused_opt`

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4c_fused_opt` 434.6 (5 runs, cv 0.1%)
- previous:   `resnet50/stage4b_compile` 428.2 (5 runs, cv 0.9%)
- **step x 1.01** (+1.5%): within run-to-run noise (no measurable change)
- vs baseline: x 5.45
