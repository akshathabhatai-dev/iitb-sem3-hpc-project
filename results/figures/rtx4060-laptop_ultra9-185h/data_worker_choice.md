# data_worker_choice.png

- machine: `rtx4060-laptop_ultra9-185h`; command: `uv run python -m analysis.plots data`

How the worker count follows from loader_supply.csv (loader only, no GPU work, 30 s per point; 0 workers left out). GPU demand per pipeline = the fastest measured stage it feeds in the stages suite; the last pipeline is also judged against the ~450 images/s end-of-ladder estimate. Rule (RUNBOOK §2.1): the smallest count in the efficient part of the curve whose supply is at least 3x the demand of every stage it feeds; more workers only add throughput the GPU cannot consume. Smallest count meeting 3x: Baseline 2, 2a 1, 2b 2, 2b projected 2. Chosen: 8 (shaded): the margin column below leaves room for cold-cache runs and a faster GPU later, while past it each added worker brings fewer images/s and costs more CPU per image (the CPU has 6 P-cores; further workers share slower E-cores and one power budget).

| pipeline | GPU demand images/s | supply at 8 | margin | vs estimate | efficiency | gain per worker | CPU ms per image | machine CPU |
|---|---|---|---|---|---|---|---|---|
| JPEG files, float (Base) | 117 | 1222 | 10.4x | - | 62 % | 107 | 6.3 | 52 % |
| JPEG files, uint8 (2a) | 118 | 2103 | 17.9x | - | 68 % | 178 | 3.7 | 52 % |
| shards, uint8 (2b) | 328 | 4608 | 14.0x | 10.2x | 68 % | 309 | 1.8 | 48 % |
