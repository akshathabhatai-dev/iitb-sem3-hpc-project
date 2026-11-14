---
name: suite-composition
description: Use when writing or editing a benchmark suite or reasoning about which runs a suite will (re)run - "add to the suite", "new suite", "data x compute matrix", "compose configs", "why did it re-run / skip", "resume the suite", repeats, cooldown. Covers configs/suites/*.toml, hpc/bench.py, the inline "a.toml + b.toml[compute]" syntax in hpc/config.py, and config_hash.
---

# Suites

A suite is `configs/suites/<name>.toml`, run with `uv run python -m hpc.bench --suite <name>` (flags: `--repeats N`
overrides the file, `--only SUBSTR ...` keeps the configs whose path contains one of them, `--dry-run`, `--force` dev
only). Rows go to `results/raw/<machine>/<name>.csv`; the suite name is the CSV name.

Two suites exist:
- `stages`: every stage toml of both models in ladder order (each right after the stage it inherits), 5 repeats. It is
  timed one stage at a time with `--only <model>/<stage>` while working through the guides, or all at once (interleaved)
  without. `final.toml` stays out: it equals the last stage (same hash). A new stage goes in at its ladder position.
- `final_matrix`: inline compositions (loader level x compute level) plus the GPU-demand rows, 3 repeats.

`analysis.tables` compares each config with the nearest stage it inherits **in the same suite** (`step x`), so a stage's
parent must be in the suite for its speedup to mean "this one change".

## Fields (all read by hpc/bench.py)

| Field | Default | Meaning |
|---|---|---|
| `configs` | required | list of config paths from the repo root, or inline compositions |
| `repeats` | 3 | `stages` uses 5 |
| `warm_cache` | false | run `tools.warm_cache` once first (reads Food-101 JPEGs + shards into RAM); true in every current suite |
| `cooldown_temp_c` | 60 | before each run, wait until GPU temp <= this ... |
| `cooldown_max_s` | 60 | ... for at most this long (current suites: 80 C / 60 s, a safety gate only) |
| `extra_args` | [] | appended to every `hpc.train` command (unused so far; see the `--set` caveat below) |

Start the file with a comment saying what the suite measures and its run time, like the existing ones. Runs are
interleaved round-robin (r0: A B C, r1: A B C, ...), each in a fresh process.

## Inline composition

`"configs/resnet50/stage2b_shards.toml + configs/resnet50/stage4c_fused_opt.toml[compute]"`: each part is fully
resolved (its own `inherits`), `[section]` keeps only that table, parts merge left to right. Use it to run one
stage's data under another's compute; never create overlay files. The row's `config` is `stage2b_shards+stage4c_fused_opt[compute]`.
`tools.smoke_configs` smoke-tests every composition found in any suite.

## What re-runs

`config_hash` = SHA-1 of the fully resolved config without `meta` (so not the file name or path). `hpc.bench` skips
every `(config_hash, repeat)` already in the suite's CSV **of this machine** (`results/raw/<machine>/`, see
`hpc/machine.py`; runs measured on another machine never count as done here):
- renaming or moving a config file keeps its rows (same hash);
- changing any resolved key re-runs it, including a key changed in a parent: every descendant gets a new hash;
- a composition and the single file it equals share a hash, so they are the same run;
- raising `repeats` adds only the new repeat indices; lowering it skips nothing already done;
- `--set` overrides (in `extra_args`, or the cold runs' `run.cache_state=cold`) break resuming: `hpc.bench`
  hashes the config without them, `hpc.train` writes the hash with them, so those runs never count as done and
  re-run every time. Put a changed setting in a config file instead.

Always check with `--dry-run` before a long run. Cold-cache rows come from `tools\capture.bat -Tool cold` into
`step1_cold` / `step2_cold` and do not resume: a second run adds a second set of repeats.

Then run the docs-sync skill (RUNBOOK lists each suite, its time and its "done when").
