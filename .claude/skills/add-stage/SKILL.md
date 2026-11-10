---
name: add-stage
description: Use when adding, inserting, renaming or changing an optimisation rung/stage/variant config - "add a stage", "new optimisation", "try X as a config", "change stage N", "update final.toml" - anything under configs/resnet50/ or configs/bert/ (stage<N><letter>_<change>.toml, baseline.toml, final.toml).
---

# Adding a stage

1. **Check the parent is not being changed in place.** A rung with any row in a suite CSV is frozen
   (`uv run python -m tools.query_results --suite <suite> --config <model>/<stage> --summary` for stages and
   final_matrix). Never edit `baseline.toml`. Only exception: unmeasured calibrations in
   RUNBOOK section 2 (`stage1a_workers` worker count, `stage4b_compile` compile mode).
2. **Name it** `configs/<model>/stage<N><letter>_<change>.toml`. N = proposal stage: 1 data loading, 2 moving &
   storing data, 3 number precision, 4 fewer/bigger GPU ops, 5 padding (BERT). Letter = next free in that stage.
3. **Write it**: a header comment `# Stage <N><letter> (<proposal stage name>): <what changes and why>` (the guides'
   section 6 relies on it), `inherits = "<parent>.toml"` (path relative to the file; a list merges left to right),
   then only the keys that change:
   - `[data]` input pipeline: `source` (resnet50 `files|shards|replay_gpu|synthetic_gpu`; bert
     `on_the_fly|pretokenized|synthetic_gpu`), `root`, `num_workers`, `persistent_workers`, `prefetch_factor`,
     `pin_memory`, `transfer` (`float_cpu|uint8_gpu`), `prefetcher` (`none|stream`); bert `max_length`,
     `padding` (`max_length|dynamic|buckets`), `pad_multiple`, `buckets`.
   - `[compute]` GPU side: `precision` (`fp32_ieee|tf32|bf16|fp16`), `channels_last`, `compile`
     (`none|default|reduce-overhead|max-autotune`), `cudnn_benchmark`, `sync_every_step`, `fused_optimizer`, bert `attn`
     (`eager|sdpa`).
   - `[run]` workload (model, batch_size, lr, seed, ...): changing it changes the experiment, not an optimisation.
   - `[bench]` is the measurement protocol: never per stage.
4. **Pitfalls.** Keys are read with `.get(default)` and not validated: a typo is silently ignored but still changes
   `config_hash`. A new knob needs code in `hpc/` that reads it, with a default equal to today's behaviour; do not add it
   to `baseline.toml` or any measured parent (it changes the hash of every descendant, so every suite re-runs them).
   Inserting mid-chain means re-pointing the next stage's `inherits`, which changes it and everything after: if those
   are measured, branch instead (like BERT 5a/5b, both on 4c) or append at the end.
5. **final.toml** is just `inherits = "<last stage>.toml"`. Re-point it only if the new stage becomes the last one.
   It is not in any suite (it would duplicate the last stage); its profiles and convergence runs follow the pointer.
6. **Add it to `configs/suites/stages.toml`** (see the suite-composition skill) right after the stage it inherits,
   so `analysis.tables` can give its `step x` over that parent. Time it with
   `uv run python -m hpc.bench --suite stages --only <model>/<stem>`, then `uv run python -m analysis.tables --stage <model>/<stem>`.
7. **Smoke-test only it**: `uv run python -m tools.smoke_configs --only <model>/<stem> --skip-converge`. `--only` is a
   substring of the config path (and of suite compositions), so `stage3b` alone matches both models. It rewrites the
   committed `results/notes/smoke_summary.md` with just this subset: `git checkout results/notes/smoke_summary.md`
   afterwards unless the full gate was run. Compile stages and all BERT configs fail while Smart App Control is on (it
   was on at 2026-10-25; docs/GUIDE_bert.md section 8): a machine block, not a config bug.
8. **Docs**: add the stage to the README stage table and to the section-6 "what to capture" table of
   `docs/GUIDE_<model>.md`, then run the docs-sync skill.
