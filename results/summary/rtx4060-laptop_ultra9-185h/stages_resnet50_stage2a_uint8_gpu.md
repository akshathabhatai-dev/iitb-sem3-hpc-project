# resnet50/stage2a_uint8_gpu vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 16:50
- command: `uv run python -m analysis.tables --stage resnet50/stage2a_uint8_gpu`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2a_uint8_gpu` 117.8 (5 runs, cv 0.2%)
- previous:   `resnet50/stage1b_prefetch` 117.0 (5 runs, cv 0.7%)
- **step x 1.01** (+0.7%): within run-to-run noise (no measurable change)
- vs baseline: x 1.85
