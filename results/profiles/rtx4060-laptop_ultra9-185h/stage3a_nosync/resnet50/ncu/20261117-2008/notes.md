# stage3a_nosync · resnet50 · ncu · 2026-11-17 20:09

- machine: rtx4060-laptop_ultra9-185h
- commit: 6fe374c (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool ncu -Kernels splitK_interior`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `splitK_interior` | 49.6 | 72.8 | 0.0 | 40.7 | 23.6 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_splitK_interior_nn_v1` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

- [ ] `sol_<i>.png`
- [ ] `roofline_<i>.png`
- [ ] `pipes_<i>.png`
