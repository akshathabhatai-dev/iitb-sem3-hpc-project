# baseline · resnet50 · pyspy · 2026-10-27 22:38

- commit: 4e5e36d (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage baseline -Tool pyspy`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Flamegraph

`flamegraph.svg`: open it in a browser (click to zoom, Ctrl+F to search).

- share of samples in decode / crop+resize / to-tensor / normalise: TODO
