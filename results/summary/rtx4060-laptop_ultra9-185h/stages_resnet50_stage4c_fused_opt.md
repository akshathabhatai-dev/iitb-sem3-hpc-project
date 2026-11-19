# resnet50/stage4c_fused_opt vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-19 12:28
- command: `uv run python -m analysis.tables --stage resnet50/stage4c_fused_opt`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage4c_fused_opt` 358.0 (5 runs, cv 0.2%)
- previous:   `resnet50/stage4b_compile` 352.4 (5 runs, cv 1.0%)
- **step x 1.02** (+1.6%): within run-to-run noise (no measurable change)
- vs baseline: x 5.61
