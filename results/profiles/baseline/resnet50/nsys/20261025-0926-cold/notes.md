# baseline · resnet50 · nsys · 2026-10-25 09:26 · COLD file cache

- commit: 304a3bd
- pre-flight: passed
- cache: **cold**. Food-101 had dropped out of the Windows file cache since the last session (no reboot; last boot
  2026-10-18). A check right after: 400 random train JPEGs read in 1.12 ms/file the first time and 0.08 ms/file the
  second time (14× slower from disk). The `warm_cache` run that followed read 7.16 GiB at 390 MiB/s (cold, 16 threads).
- command: as in `../20261025-0938/notes.md`
- use: not the baseline evidence (that is `20261025-0938`, warm). Kept as a contrast for the storage stage: the same
  20 steps with the JPEGs coming from the NVMe.

| Metric | Cold (this) | Warm (`20261025-0938`) |
|---|---|---|
| load share | 37 % (366 of 992 ms) | 30 % (264 of 887 ms) |
| GPU busy | 62 % | 69 % |
| kernels / syncs / H2D per step | 676 / 3 / 38.5 MB | 676 / 3 / 38.5 MB |

Partly cold, not a clean cold run: the 45-s warmup and the 20 steps read ~4,500 of 75,750 files, mostly for the first
time. For the cold-cache **timing**, use GUIDE_resnet50.md §7b (RAMMap empty standby list, then 3 bench repeats).
