---
name: docs-sync
description: Use after ANY change to a command, CLI flag, config, stage, suite, output path or profiling step, and whenever a plan is approved - "update the docs", "sync the runbook", "save the plan". Covers docs/RUNBOOK.md, docs/GUIDE_resnet50.md, docs/GUIDE_bert.md, README.md, CLAUDE.md, docs/plan/, .claude/skills/.
---

# Docs sync checklist

Grep for the changed name (flag, config stem, suite, path) across `docs/`, `README.md`, `CLAUDE.md`, `.claude/skills/`
and fix every hit; do not reread whole guides.

1. **docs/RUNBOOK.md** (timing): the section that runs the changed suite/config (sections 1-5), section 6 "profile any
   stage", section 8 time budget if run length changed, section 9 troubleshooting if a new failure mode exists. Every
   item keeps command, time, output, "done when".
2. **docs/GUIDE_resnet50.md** and **docs/GUIDE_bert.md** (profiling), together: section 3 command table and options,
   the "commands the script runs" details blocks in sections 4-5, section 6 per-stage table (one row per stage),
   troubleshooting. A change to one guide usually belongs in the other too.
3. **README.md**: stage table (configs per proposal stage) and the Running table.
4. **CLAUDE.md**: the plan list under "Plans" (one line per plan: what it decided + link); keep rules as one line each.
5. **Skills** in `.claude/skills/`: commands, flags and defaults quoted there (quick-bench, profiling-capture,
   suite-composition, add-stage, results-query).
6. Re-check every command touched against its argparse (`hpc/train.py`, `hpc/bench.py`, `hpc/env.py`,
   `tools/*.py`) or the `param()` block of `tools/capture.ps1`.

## Approved plans

Before implementing an approved plan, save it verbatim (no edits, no summary) to
`docs/plan/YYYY-MM-DD-<slug>.md`, using today's date and a short kebab-case slug, then add its line to the CLAUDE.md
plan list. If it supersedes an earlier plan, say so in that line.
