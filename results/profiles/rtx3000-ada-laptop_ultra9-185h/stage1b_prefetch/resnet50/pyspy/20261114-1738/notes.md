# stage1b_prefetch · resnet50 · pyspy · 2026-11-14 17:40

- commit: 2142dab (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage1b_prefetch -Tool pyspy`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Flamegraph

`flamegraph.svg`: open it in a browser (click to zoom, Ctrl+F to search).

- share of samples in decode / crop+resize / to-tensor / normalise
  (parsed from the SVG's frame titles: 6,235 samples in all; only active samples, py-spy drops idle ones)
  - main thread 2,812 (45.1 %): `loss.item()` at `hpc\train.py:113` 2,637 (42.3 %), forward launch at `:100` 157 (2.5 %)
  - pin-memory thread (`_pin_memory_loop`) 274 (4.4 %)
  - 8 DataLoader workers 2,982 (47.8 %, 335–393 each, ~12 % of the 3,000 possible per process). Shares of the workers'
    samples: decode + RGB convert 26.9 % plus file open 6.9 % (33.8 %), crop+resize 13.9 %, to-tensor 1.4 %,
    normalise 29.6 %, to-float 3.6 %, collate 4.8 %, other transform overhead ~9.9 %, rest ~3 %
