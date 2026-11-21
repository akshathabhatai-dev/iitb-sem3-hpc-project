# data_worker_choice.png

- machine: `rtx3000-ada-laptop_ultra9-185h`; command: `uv run python -m analysis.plots data`

How the worker count follows from loader_supply.csv (loader only, no GPU work, 30 s per point; 0 workers left out). GPU demand per pipeline = the fastest measured stage it feeds in the stages suite; the last pipeline is also judged against the ~450 images/s end-of-ladder estimate. Rule (RUNBOOK §2.1): the smallest count in the efficient part of the curve whose supply is at least 3x the demand of every stage it feeds; more workers only add throughput the GPU cannot consume. Smallest count meeting 3x: Baseline 2, 2a 1, 2b 2, 2b projected 2. Chosen: 8 (shaded): the margin column below leaves room for cold-cache runs and a faster GPU later, while past it each added worker brings fewer images/s and costs more CPU per image (the CPU has 6 P-cores; further workers share slower E-cores and one power budget).

| pipeline | GPU demand images/s | supply at 8 | margin | vs estimate | efficiency | gain per worker | CPU ms per image | machine CPU |
|---|---|---|---|---|---|---|---|---|
| JPEG files, float (Base) | 118 | 1536 | 13.0x | - | 69 % | 109 | 5.3 | 44 % |
| JPEG files, uint8 (2a) | 118 | 2424 | 20.6x | - | 65 % | 155 | 3.4 | 45 % |
| shards, uint8 (2b) | 435 | 4817 | 11.1x | 10.7x | 65 % | 336 | 1.7 | 41 % |
