# Stream prefetcher: wait for batch i before queuing batch i+1 (2026-11-14)

## Context

The stage 1b Nsight Systems capture (`results/profiles/stage1b_prefetch/resnet50/nsys/20261110-1832`) shows a ~6 ms
GPU gap at every step boundary although `prefetcher = "stream"`. The gap is the H2D copy, and compute waits for it:

- nsys *GPU in use* (kernels + copies) 99.3 % vs *GPU busy* (kernels only) 98.2 %: ~6.2 ms per 565 ms step in which a
  copy runs and no kernel does = the 38.5 MB copy (6.0 ms). Stage 1a, whose copy is on the default stream by design:
  97.9 − 95.2 % ≈ 15.4 ms = its 15.5 ms copy. An overlapped copy makes the difference ~0.
- The NVTX GPU projection puts both copies inside `load` (2 GPU ops, 6.0 ms projected vs 0.75 ms CPU): they are issued
  after the previous step's `loss.item()` returned, when the GPU is already idle (launch latency 61 µs).
- Suite: step − GPU time = 6.6 ms in 1b vs 0.7 ms in 1a.

Cause, `hpc/data/vision.py` `StreamPrefetcher`: `__next__` returns batch i and immediately `_preload()`s batch i+1 on
the side stream; `wait()` (called next, as `to_device`) then does `current_stream().wait_stream(side)`, which waits for
*everything* queued on the side stream, including batch i+1's copy. With `loss.item()` every step (until stage 3a) the
CPU cannot run ahead, so every step runs [copy i+1] then [compute i]. 1b's measured +3 % came from pinned memory
(copy 15.5 → 6.0 ms), not from overlap. The CUDA-event timer puts the wait in neither `h2d` nor `gpu_step` (only
step − GPU shows it), which is why `docs/QA_resnet50.md` attributed the 6.6 ms to the `loss.item()` slit.

Decision (2026-11-14): fix in place and re-time 1b. 1b's config intent ("copies batch i+1 while batch i computes")
never ran, and no stage after it has been measured.

## Changes

1. **`hpc/data/vision.py` `StreamPrefetcher`** (the NVIDIA Apex prefetcher pattern): `__next__` makes the current
   stream `wait_stream(side)` and `record_stream`s the batch *before* `_preload()` queues batch i+1, so the wait covers
   only batch i's copy; `wait()` returns the batch unchanged (keeps `make_source`'s `(iterator, to_device)` interface).
2. **`results/raw/stages.csv`**: move the 5 `resnet50/stage1b_prefetch` rows (pre-fix code) into
   `results/raw/stages_1b_waitstream.csv` (same columns), so `hpc.bench` re-runs 1b and `analysis.tables` uses only
   fixed runs. Back up `stages.csv` first (it is untracked). Run folders stay where they are.
3. **Old capture `20261110-1832`**: kept as the before-fix evidence; a note at the top of its `notes.md`.
4. **Docs** (docs-sync): `docs/QA_resnet50.md` stage 1b (the gap question, diagnosis, fix, corrected attribution of
   the 6.6 ms and of stage 3a's ceiling, re-time steps); `docs/PROFILING_CONCEPTS.md` (stream-wait ordering in §5
   traps, the 1b row in §8, the worked example in §10); `docs/GUIDE_resnet50.md` §6 row `stage1b_prefetch` (what
   overlap must look like and how to check it from `notes.md`); `CLAUDE.md` plan line.

## Verification

- Dev run (`--suite adhoc --force`, not data, rows deleted afterwards), before vs after the fix on the same settings:
  `step_ms_p50 − gpu_step_ms_p50` drops from ~6–7 ms to ~1 ms.
- Smoke: `uv run python -m tools.smoke_configs --only resnet50/stage1b --skip-converge`, then
  `git checkout results/notes/smoke_summary.md`.
- By the user, machine idle, Nsight closed: `uv run python -m hpc.bench --suite stages --only resnet50/stage1b_prefetch`
  (~20 min) → `uv run python -m analysis.tables --stage resnet50/stage1b_prefetch` (expect step ≈ 543 + ~1 ms,
  ~117.5 img/s, step x vs 1a ≈ 1.04) → `tools\capture.bat -Stage stage1b_prefetch -Tool nsys`: the Stream 13 copy sits
  under the step's first kernels, no gap at the boundary, *GPU in use* − *GPU busy* ≈ 0.

## Update during implementation (2026-11-14)

The prefetcher fix alone did not change the suite's step − GPU (6.5 → 6.9 ms in dev runs). torch.profiler timelines
of real steps (copy share run under a kernel) found a second cause in the measurement: `StepTimer`'s CUDA timing
events. When the compute stream's last operation was `loss.item()`'s device-to-host copy, a timing event recorded
after the next batch's copy is queued waits behind that copy, and the step's kernels wait for the event (fixed order
without the timer: 91–95 % of the copy hidden; with it: 0 %). A matmul reproduction needs both the timing event and a
preceding `.item()` (with `torch.cuda.synchronize()` instead, or non-timing events, it overlaps). Running the step on a
non-default stream and a host-side wait did not avoid it; a one-element kernel on the compute stream before the first
event did.

Added change: **`hpc/timing.py` `StepTimer.begin_step`** launches a one-element kernel before recording the step's
first event (~10 µs per step; no effect from stage 3a on, which has no `loss.item()`). `tools/profile_run.py` does not
use `StepTimer`, so nsys captures only ever had the prefetcher cause.

Verified: real DataLoader + `StepTimer`, both fixes: copy 91 % hidden, boundary gap ~8 → ~1.2 ms; dev run through
`hpc.train` step − GPU 6.5 → 1.1 ms (543 ms per step, 117.8 img/s at full clock; `--force`, not data). Smoke:
`resnet50/stage1b` (and its 4a composition) and `resnet50/stage2a` pass; the 4c composition fails on the known Smart App
Control block.

Correction (after the re-capture `20261114-1332`, GPU utilisation 100.2 %): nsys's GPU utilisation adds copy time to
kernel time, so utilisation − busy is the copy time whether or not it overlaps; the Context's first bullet and the
"*GPU in use* − *GPU busy* ≈ 0" check above are wrong as indicators. Overlap shows as GPU busy rising (98.2 → 99.1 %),
utilisation above 100 %, and the copy beside the kernels on the timeline. The diagnosis rested on the timeline, the
torch.profiler share-hidden measurements and the suite's step − GPU, and stands.
