# resnet50/stage3a_nosync vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-16 17:23
- command: `uv run python -m analysis.tables --stage resnet50/stage3a_nosync`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/stage3a_nosync` 129.7 (5 runs, cv 0.5%)
- previous:   `resnet50/stage2b_shards` 117.8 (5 runs, cv 0.1%)
- **step x 1.10** (+10.1%): measurable
- vs baseline: x 2.03
