# resnet50/stage2b_shards vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-15 20:31
- command: `uv run python -m analysis.tables --stage resnet50/stage2b_shards`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- previous:   `resnet50/stage2a_uint8_gpu` 117.8 (5 runs, cv 0.2%)
- **step x 1.00** (+0.1%): within run-to-run noise (no measurable change)
- vs baseline: x 1.85
