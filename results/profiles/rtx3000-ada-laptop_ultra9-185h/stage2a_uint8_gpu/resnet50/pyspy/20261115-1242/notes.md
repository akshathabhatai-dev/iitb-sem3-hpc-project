# stage2a_uint8_gpu · resnet50 · pyspy · 2026-11-15 12:44

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage2a_uint8_gpu -Tool pyspy`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Flamegraph

`flamegraph.svg`: open it in a browser (click to zoom, Ctrl+F to search).

- share of samples in decode / crop+resize / to-tensor / normalise: TODO
