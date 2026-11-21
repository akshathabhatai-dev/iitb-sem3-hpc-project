# resnet50/stage2a_uint8_gpu vs the stage before it

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 12:40
- command: `uv run python -m analysis.tables --stage resnet50/stage2a_uint8_gpu`

Suite `stages` on machine `rtx3000-ada-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2a_uint8_gpu` 117.6 (5 runs, cv 0.3%)
- previous:   `resnet50/stage1b_prefetch` 117.8 (5 runs, cv 51.9%)
- **step x 1.00** (-0.1%): within run-to-run noise (no measurable change)
- vs baseline: x 1.48
