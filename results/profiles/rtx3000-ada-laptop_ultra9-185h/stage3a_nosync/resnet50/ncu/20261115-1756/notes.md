# stage3a_nosync · resnet50 · ncu · 2026-11-15 17:59

- machine: rtx3000-ada-laptop_ultra9-185h
- commit: cf440f7 (with uncommitted changes)
- pre-flight: passed (tools/profile_run.py refuses to start otherwise)
- cache: warm (tools.warm_cache ran just before)
- command: `tools\capture.bat -Model resnet50 -Stage stage3a_nosync -Tool ncu -Kernels splitK_interior,stridedB_small,bn_bw_1C11`
- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)

## Per kernel (percentages only: ncu locks the clocks)

| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |
|---|---|---|---|---|---|---|---|
| 1 | `splitK_interior` | 35.5 | 62.3 | 0.0 | 28.9 | 23.6 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_splitK_interior_nn_v1` |
| 2 | `stridedB_small` | 60.1 | 48.1 | 0.0 | 48.7 | 22.3 | `_5x_cudnn_ampere_scudnn_128x64_stridedB_small_nn_v1` |
| 3 | `bn_bw_1C11` | 26.3 | 85.6 | 0.0 | 10.1 | 63.9 | `void bn_bw_1C11_singleread<float, 512, 1, 1, 2, 0>(bn_bw_1C11_args<T1>)` |

Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.

## Screenshots (per kernel i)

- [ ] `sol_<i>.png`
- [ ] `roofline_<i>.png`
- [ ] `pipes_<i>.png`
