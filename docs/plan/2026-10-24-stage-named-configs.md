# Plan — Stage-named configs that map 1:1 onto the proposal's stages 0–5

## Context

`configs/` holds 48 TOML files, and it's hard to see how they relate to the 6 stages in
`docs/HPC-Capstone-Proposal.pdf` (0 Baseline, 1 Data loading, 2 Moving & storing data, 3 Number
precision, 4 Fewer/bigger GPU ops, 5 Padding — BERT only). The rung names (`r1_workers`, `c3_bf16`,
`bc6_fused`, …) come from the study plan, not the proposal. There are also three identical "naive"
files per model, `loader.toml` pointers, 3 compute overlays that duplicate stage settings, and the
Step-1 diagnostics all sit in one flat folder.

Decisions already made by the user:
- **Keep one file per change** (the proposal promises "every change is saved as its own small settings file"), and **name each file by its stage**.
- **BERT stage 5 (padding) sits on top of stage 4**, following the proposal's order. The BERT final becomes stage 5b.
- **Keep `final.toml`** as a one-line pointer, so `--variant final`, `analysis.compare`'s defaults and the RUNBOOK keep working.
- **Replace the overlays with stage sections.** The data × compute matrix borrows the `[compute]` table of a stage file instead of a separate overlay file.
- **Stay on TOML.**

Rungs from stage 1 onward and the matrix have **not been measured yet**, so renaming them is free. The Step-1 configs **are measured** and their suites are complete. They keep their stems and settings (verified by `config_hash`). They only move into a subfolder.

## Target layout

```
configs/resnet50/
  baseline.toml                 stage 0  (full settings; absorbs base.toml)
  stage1a_workers.toml          ← r1_workers
  stage1b_prefetch.toml         ← r2_pinned_prefetch
  stage2a_uint8_gpu.toml        ← r3_uint8_gpu
  stage2b_shards.toml           ← r4_shards
  stage3a_nosync.toml           ← c1_runtime   (inherits stage2b_shards directly; loader.toml removed)
  stage3b_tf32.toml             ← c2_tf32
  stage3c_bf16.toml             ← c3_bf16
  stage4a_channels_last.toml    ← c4_channels_last
  stage4b_compile.toml          ← c5_compile
  stage4c_fused_opt.toml        ← c6_fused_opt
  final.toml                    inherits = "stage4c_fused_opt.toml"
  step1/   r0_naive, s0_synthetic_gpu, s0_replay_gpu, s1_synthetic_cpu_pageable,
           s1_synthetic_cpu_pinned, s1_replay_cpu, d0_naive_1thread   (inherits "../baseline.toml")
  (overlays/ deleted)

configs/bert/
  baseline.toml                 stage 0  (full settings; absorbs base.toml)
  stage2a_pretokenized.toml     ← b1_pretokenized   (no stage 1 for BERT: proposal stage 1 is image prep)
  stage3a_nosync.toml           ← bc1_nosync        (inherits stage2a_pretokenized directly)
  stage3b_tf32.toml             ← bc2_tf32
  stage3c_bf16.toml             ← bc3_bf16
  stage4a_sdpa.toml             ← bc4_sdpa
  stage4b_compile.toml          ← bc5_compile
  stage4c_fused_opt.toml        ← bc6_fused
  stage5a_dynamic_pad.toml      ← b2_dynamic_pad, now inherits stage4c_fused_opt   (DESIGN CHANGE)
  stage5b_buckets.toml          ← b3_buckets,     now inherits stage4c_fused_opt   (= today's bert/final)
  final.toml                    inherits = "stage5b_buckets.toml"
  step1/   b0_naive, s0_synthetic_gpu, s0_replay_gpu, s1_synthetic_cpu_pageable, s1_replay_cpu
```

Naming rule: `stage<N><letter>_<change>.toml`. Each file inherits the previous letter, or the last
file of the previous stage. Stage 5a and 5b are alternatives, so both inherit stage 4c.
Count: 48 → 41 files. The top level of each model folder now reads as the proposal's table.

## Matrix without overlays

Each overlay duplicates a stage file's resolved `[compute]` table:
- `compute_fp32_naive` = baseline compute. This column needs nothing, because stage 1b and 2b already run on naive compute.
- `compute_bf16_nhwc` = `stage4a_channels_last`.
- `compute_compiled` = `stage4c_fused_opt`.

In `hpc/config.py` `load()`, a composition part may be `file.toml[section]`, which keeps only that
table of the resolved file. This is ~5 lines inside the existing `"+"` branch: split off `[section]`
before building the `Path`. The meta name for that part is `<stem>[<section>]` and `meta.file` keeps
the part text. `final_matrix.toml` becomes:

```toml
configs = [
  "configs/resnet50/baseline.toml",
  "configs/resnet50/baseline.toml + configs/resnet50/stage4a_channels_last.toml[compute]",
  "configs/resnet50/baseline.toml + configs/resnet50/stage4c_fused_opt.toml[compute]",
  # same three for stage1b_prefetch.toml and stage2b_shards.toml
  "configs/resnet50/step1/s0_replay_gpu.toml + configs/resnet50/stage4a_channels_last.toml[compute]",
  "configs/resnet50/step1/s0_replay_gpu.toml + configs/resnet50/stage4c_fused_opt.toml[compute]",
]
```

## Steps

1. **Record hashes first.** Write a scratchpad script that loads every config, and every suite entry including compositions, with `hpc.config.load`. It dumps `{spec: config_hash}` to JSON and is used again in step 7.
2. **Config loader** (`hpc/config.py`): add the `[section]` part support above, and update the module docstring and its examples to stage names (no overlays, no Project-5-only scope).
3. **Configs** (use `git mv` so history follows):
   - Move each `base.toml`'s content into `baseline.toml` and delete `base.toml`. The header comment says this is stage 0, frozen.
   - Rename the rungs as in the table. Update each `inherits`, and update the header comment to name its proposal stage (e.g. `# Stage 3c (Number precision): BF16 autocast …`).
   - Delete both `loader.toml` files. Stage 3a inherits the last stage-2 file directly. Its comment carries the Project-1-only re-scope note (point it at `stage1b_prefetch.toml`).
   - BERT: `stage5a`/`stage5b` inherit `stage4c_fused_opt.toml`. `final.toml` becomes `inherits = "stage5b_buckets.toml"` with no own keys.
   - Move the Step-1 files into `configs/<model>/step1/` with `inherits = "../baseline.toml"`. `hpc/config.py:46` already resolves `../` parents.
   - Delete `configs/resnet50/overlays/`.
4. **Suites** (`configs/suites/*.toml`). Rewrite the paths; the selection stays the same:
   - `step1_baseline`, `step1_replay`: point at the `step1/` paths. Both are complete, so they won't be re-run.
   - `step2_data`: ResNet baseline, 1a, 1b, 2a, 2b; BERT baseline, 2a. BERT padding moves out of this suite.
   - `step3_compute`: ResNet 2b, 3a–4c; BERT 2a, 3a–4c, **5a, 5b**.
   - `final`: the same headline picks under their new names (ResNet baseline, 1a, 2a, 2b, 3c, 4a, final; BERT baseline, 2a, 3c, 4c, final).
   - `final_matrix`: as shown above.
5. **Code that names configs.**
   - `analysis/plots.py` `fig_matrix`: rows become `baseline` / `stage1b_prefetch` / `stage2b_shards`, and columns become FP32 (the row config alone), `stage4a_channels_last[compute]` and `stage4c_fused_opt[compute]`.
   - `analysis/plots.py` `fig_supply_demand`:
     - The demand keys become the `[compute]` names.
     - The Step-1 lookup (`:277`) currently matches `config_file == "configs/resnet50/s0_replay_gpu.toml"`. It should match `config == "s0_replay_gpu"` and `run.model == "resnet50"`, so it works for the committed rows (old path) and any future ones (new path).
   - `tools/smoke_configs.py`: drop the now-dead `"overlays"` exclusion and its docstring mention. `rglob` already picks up `step1/`.
   - `tools/check_pipelines.py:41`: `stage2a_uint8_gpu.toml`.
   - `tools/mb_thermal.py:34`: default config becomes `configs/resnet50/step1/s0_synthetic_gpu.toml`.
   - Docstrings and examples: `tools/profile.py`, `tools/mb_loader.py`, `tools/max_batch.py`, `tools/build_shards.py`, `hpc/train.py`, `hpc/data/vision.py`, `hpc/data/text.py` (`base.toml` → `baseline.toml`), `analysis/compare.py`, `analysis/tables.py`.
6. **Docs.**
   - `docs/RUNBOOK.md`: update every command/config path, including the `max_batch` lines (`base.toml` → `baseline.toml`). Also update:
     - the Calibrate section (2.1 sets `stage1a_workers`; 2.2 sets `stage4b_compile`);
     - the "why ~1.8× not 2×" note (`stage3b_tf32` → `stage3c_bf16`);
     - the Project-1-only re-scope line (now edits `stage3a_nosync.toml`).
   - `README.md`: replace the `configs/` line (which mentions overlays) with a short table of proposal stages → config files, and fix the `base.toml` examples.
   - `CLAUDE.md`: one line on the naming rule (`configs/<model>/stage<N><letter>_<change>.toml`; Step-1 diagnostics in `step1/`; the matrix borrows `file.toml[compute]`).
   - Save this plan verbatim to `docs/plan/2026-10-24-stage-named-configs.md` and link it from CLAUDE.md as the current execution plan.
   - Leave untouched: older `docs/plan/*` (verbatim history) and committed `results/raw/*.csv` (raw data).
7. **Verify** (below).

## Verification

1. **Hash check** (step-1 script, run again). Every moved or renamed config has the same `config_hash` as its predecessor. That covers:
   - Step-1 files, `baseline`, all ResNet stages, BERT stages 2a–4c, `bert/stage5b_buckets` (= old `bert/final`) and both `final.toml`;
   - every matrix cell, e.g. `stage1b_prefetch + stage4a_channels_last[compute]` == old `r2_pinned_prefetch + overlays/compute_bf16_nhwc`, and `stage1b_prefetch` alone == old `r2 + compute_fp32_naive`.

   The only new hash is `bert/stage5a_dynamic_pad`, which is the intended design change.
2. `uv run python -m hpc.bench --suite <s> --dry-run` for all 6 suites: every entry resolves.
3. Grep for every old name: `r[1-4]_`, `c[1-6]_`, `b[1-3]_`, `bc[1-6]_`, `loader.toml`, `base.toml`, `overlays`, `compute_fp32_naive|compute_bf16_nhwc|compute_compiled`, and flat `s0_`/`s1_`/`d0_` paths. Expect zero hits outside older `docs/plan/` files and `results/raw/`.
4. `uv run python -m analysis.plots step1` still renders the Step-1 figures from the committed CSVs.
5. Smoke gate (functional only, `--force`, outputs discarded; nothing else running): `uv run python -m tools.smoke_configs`.
   - The one new combination is BERT stage 5a: dynamic padding under `torch.compile`, up to 16 shapes, which depends on Dynamo's automatic dynamic shapes. If it recompiles badly, report it rather than silently changing the design.
   - This also regenerates `results/notes/smoke_summary.md` with the new names.
6. Commit only when asked.
