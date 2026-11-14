# baseline · resnet50 · pyspy · 2026-11-10 16:19

- commit: 158eb5a (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage baseline -Tool pyspy`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Flamegraph

`flamegraph.svg`: open it in a browser (click to zoom, Ctrl+F to search).

- share of samples in decode / crop+resize / to-tensor / normalise: of the loading samples (`next_batch` → `__getitem__`,
  843 of 2,999 = 28.1 % of the main thread, matching the suite's 28 % data wait): file open + JPEG decode + RGB convert
  47 % (397), crop+resize 23 % (197), normalise 12 % (97), to-float (`to_dtype`) 4 % (32), other transforms + collate
  14 % (120).
- the rest of the main thread: `loss.item()` (`hpc\train.py:113`) 66.2 % (1,984), the CPU spinning in the CUDA sync
  while the GPU computes; forward launch 1.8 %, h2d 1.4 %. Backward launches run on PyTorch's C++ autograd thread,
  which py-spy (Python frames only) does not see.
