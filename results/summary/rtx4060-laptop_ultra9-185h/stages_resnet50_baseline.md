# resnet50/baseline vs the stage before it

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-14 21:26
- command: `uv run python -m analysis.tables --stage resnet50/baseline`

Suite `stages` on machine `rtx4060-laptop_ultra9-185h`, median samples/s over the repeats (valid timing, not a profiled run):

- this stage: `resnet50/baseline` 63.8 (5 runs, cv 3.3%)
- previous:   none (stage 0)
