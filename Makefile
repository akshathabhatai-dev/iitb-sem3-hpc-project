# Makefile: thin wrappers around the repo's commands (README.md "Running", docs/RUNBOOK.md).
# GNU Make on Windows (choco install make). Run from the repo root. `make` or `make help` lists every target.
#
# Common parameters (override on the command line, e.g. `make bench-one MODEL=bert STAGE=stage3c_bf16`):
#   MODEL   resnet50 | bert                                   (default resnet50)
#   STAGE   config stem in configs/<MODEL>/, e.g. stage2b_shards (default baseline)
#   CONFIG  full config path or inline composition; defaults to configs/$(MODEL)/$(STAGE).toml
#           e.g. CONFIG="configs/resnet50/stage1b_prefetch.toml + configs/resnet50/stage4a_channels_last.toml[compute]"
#   FORCE=1 pass --force (skips pre-flight; dev only, NEVER valid benchmark data)
#   ARGS    any extra flags appended verbatim to the underlying command
#   UV      path to uv.exe (auto: `uv` on PATH, else the WinGet install location)

SHELL := cmd.exe
.SHELLFLAGS := /c
.DEFAULT_GOAL := help

UV_WINGET := $(LOCALAPPDATA)\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe
UV ?= $(if $(shell where uv 2>nul),uv,"$(UV_WINGET)")
PY := $(UV) run python

MODEL  ?= resnet50
STAGE  ?= baseline
CONFIG ?= configs/$(MODEL)/$(STAGE).toml
_FORCE  = $(if $(FORCE),--force)

.PHONY: help sync lock export-reqs data shards env-check preflight record-reference fingerprint warm-cache \
        mb-roofline mb-pcie mb-decode mb-thermal mb-cpu-threads mb-padding mb-loader machine max-batch \
        smoke-configs check-pipelines bench-one suite converge \
        query query-list query-cols tables plots \
        capture nsys ncu pyspy cold recompiles capture-summary profile-run

## ===== Help =================================================================================
## help              List every target with its parameters and a one-line usage.
##   usage: make help
help:
	@findstr /B "##" Makefile

## ===== Setup ================================================================================
## sync              Install the exact locked env (Python 3.12, torch, triton-windows) into .venv.
##   usage: make sync
sync:
	$(UV) sync --frozen

## lock              Re-resolve uv.lock after editing dependencies in pyproject.toml.
##   usage: make lock
lock:
	$(UV) lock

## export-reqs       Write requirements.lock for a non-uv env (pip install -r requirements.lock).
##   usage: make export-reqs
export-reqs:
	$(UV) export --frozen > requirements.lock

## data              Download Food-101, SST-2 and model weights into data/ (isolated mode, python -I).
##   params: ARGS="--skip-food101" | "--skip-hf" | "--data-dir D:\data"
##   usage:  make data
data:
	$(PY) -I tools/prepare_data.py $(ARGS)

## shards            Build pre-resized WebDataset shards for stage2b (one-off, ~12 min).
##   params: ARGS="--short-side 256 --quality 90 --shard-size 1000 --workers 16 --seed 0" (defaults)
##   usage:  make shards
shards:
	$(PY) -m tools.build_shards $(ARGS)

## env-check         Smoke tests of the environment -> results/machine/smoke.json.
##   usage: make env-check
env-check:
	$(PY) -m hpc.env --check

## preflight         Print the benchmark pre-flight verdict (AC power, power mode, clocks, sysmem fallback).
##   usage: make preflight
preflight:
	$(PY) -m hpc.env --preflight

## record-reference  Record the machine reference once (again after hardware/power-setting changes).
##   usage: make record-reference
record-reference:
	$(PY) -m hpc.env --record-reference

## fingerprint       Print the environment fingerprint stored with every result row.
##   usage: make fingerprint
fingerprint:
	$(PY) -m hpc.env --fingerprint

## warm-cache        Read every Food-101 JPEG and shard once so warm-cache runs really are warm.
##   usage: make warm-cache
warm-cache:
	$(PY) -m tools.warm_cache

## ===== Machine model / microbenchmarks ======================================================
## mb-roofline       GPU compute/bandwidth roofline.
##   params: SECONDS=4 (per measurement), SOAK=30 (heat-soak s), FORCE=1
##   usage:  make mb-roofline
mb-roofline:
	$(PY) -m tools.mb_roofline $(if $(SECONDS),--seconds $(SECONDS)) $(if $(SOAK),--soak $(SOAK)) $(_FORCE) $(ARGS)

## mb-pcie           Host-to-device PCIe bandwidth.
##   params: FORCE=1
##   usage:  make mb-pcie
mb-pcie:
	$(PY) -m tools.mb_pcie $(_FORCE) $(ARGS)

## mb-decode         JPEG decode rate on the CPU.
##   params: N=400 (images), ARGS="--root data/food-101-256 --label resized256"
##   usage:  make mb-decode
mb-decode:
	$(PY) -m tools.mb_decode $(if $(N),--n $(N)) $(ARGS)

## mb-thermal        Sustained-load thermal/clock trace (default config: step1/s0_replay_gpu.toml).
##   params: MINUTES=10, PRECISION=bf16, START_TEMP=50, CONFIG=..., FORCE=1
##   usage:  make mb-thermal MINUTES=5 PRECISION=bf16
mb-thermal:
	$(PY) -m tools.mb_thermal $(if $(filter command line,$(origin CONFIG) $(origin STAGE) $(origin MODEL)),--config "$(CONFIG)") $(if $(MINUTES),--minutes $(MINUTES)) $(if $(PRECISION),--precision $(PRECISION)) $(if $(START_TEMP),--start-temp $(START_TEMP)) $(_FORCE) $(ARGS)

## mb-cpu-threads    CPU thread-scaling curve + Amdahl fit -> results/raw/cpu_threads.csv.
##   params: THREADS="1 2 4 8 16", BATCH=8, MIN_S=30
##   usage:  make mb-cpu-threads THREADS="1 4 16"
mb-cpu-threads:
	$(PY) -m tools.mb_cpu_threads $(if $(THREADS),--threads $(THREADS)) $(if $(BATCH),--batch-size $(BATCH)) $(if $(MIN_S),--min-s $(MIN_S)) $(ARGS)

## mb-padding        BERT padding waste per padding policy (SST-2, CPU only).
##   params: BATCH=32, SEED=0
##   usage:  make mb-padding
mb-padding:
	$(PY) -m tools.mb_padding $(if $(BATCH),--batch-size $(BATCH)) $(if $(SEED),--seed $(SEED)) $(ARGS)

## mb-loader         Loader supply (img/s) vs num_workers for one ResNet-50 config.
##   params: STAGE / CONFIG, WORKERS="0 2 4 8 16", SECONDS=30, SKIP_STALL=1, FORCE=1
##   usage:  make mb-loader STAGE=stage2b_shards SKIP_STALL=1
mb-loader:
	$(PY) -m tools.mb_loader --config "$(CONFIG)" $(if $(WORKERS),--workers $(WORKERS)) $(if $(SECONDS),--seconds $(SECONDS)) $(if $(SKIP_STALL),--skip-stall) $(_FORCE) $(ARGS)

## machine           All machine-model microbenchmarks in sequence (roofline, pcie, decode, thermal, cpu threads).
##   usage: make machine
machine: mb-roofline mb-pcie mb-decode mb-thermal mb-cpu-threads

## max-batch         Largest batch that fits in 8 GB for a config/precision -> results/raw/max_batch.csv.
##   params: MODEL / STAGE / CONFIG, PRECISION=fp32_ieee|tf32|bf16|fp16, CHANNELS_LAST=1, MAX=512
##   usage:  make max-batch PRECISION=bf16 CHANNELS_LAST=1
max-batch:
	$(PY) -m tools.max_batch --config "$(CONFIG)" $(if $(PRECISION),--precision $(PRECISION)) $(if $(CHANNELS_LAST),--channels-last) $(if $(MAX),--max $(MAX)) $(ARGS)

## ===== Functional checks ====================================================================
## smoke-configs     Smoke-test every config (the functional gate; run after any code/config change).
##   params: ONLY=<substring of config path>, SKIP_CONVERGE=1, KEEP=1, TIMEOUT=900
##   usage:  make smoke-configs ONLY=bert/stage5
smoke-configs:
	$(PY) -m tools.smoke_configs $(if $(ONLY),--only $(ONLY)) $(if $(SKIP_CONVERGE),--skip-converge) $(if $(KEEP),--keep) $(if $(TIMEOUT),--timeout $(TIMEOUT)) $(ARGS)

## check-pipelines   Data-pipeline correctness checks (run before timing the data stages, RUNBOOK section 3).
##   usage: make check-pipelines
check-pipelines:
	$(PY) -m tools.check_pipelines $(ARGS)

## ===== Benchmarks ===========================================================================
## bench-one         One benchmark run of a config -> results/raw/$(SUITE).csv.
##   params: MODEL / STAGE / CONFIG, SUITE=adhoc, REPEAT=0, SET="bench.window_s=20 data.num_workers=4", FORCE=1
##   usage:  make bench-one MODEL=bert STAGE=stage3c_bf16
bench-one:
	$(PY) -m hpc.train --config "$(CONFIG)" --mode bench --suite $(or $(SUITE),adhoc) $(if $(REPEAT),--repeat $(REPEAT)) $(if $(SET),--set $(SET)) $(_FORCE) $(ARGS)

## suite             Run a suite (configs/suites/<SUITE>.toml), interleaved repeats, resumable (done runs are skipped).
##   params: SUITE=stages|final_matrix (required), ONLY="resnet50/stage1a_workers" (config substrings: time one stage),
##           REPEATS=N, DRY_RUN=1, FORCE=1
##   usage:  make suite SUITE=stages ONLY=resnet50/stage1b_prefetch DRY_RUN=1
suite:
	$(if $(SUITE),,$(error SUITE is required, e.g. make suite SUITE=stages ONLY=resnet50/stage1a_workers))
	$(PY) -m hpc.bench --suite $(SUITE) $(if $(ONLY),--only $(ONLY)) $(if $(REPEATS),--repeats $(REPEATS)) $(if $(DRY_RUN),--dry-run) $(_FORCE) $(ARGS)

## converge          Convergence run with an LR schedule -> results/raw/converge.csv.
##   params: MODEL / STAGE / CONFIG, EPOCHS (default 5 resnet50, 3 bert), SEED=0, EVAL_SUBSET=5000 (0 = full),
##           MAX_STEPS / EVAL_LIMIT (smoke only), SET="...", FORCE=1
##   usage:  make converge STAGE=final SEED=1
converge:
	$(PY) -m hpc.train --config "$(CONFIG)" --mode converge --epochs $(or $(EPOCHS),$(if $(filter bert,$(MODEL)),3,5)) $(if $(SEED),--seed $(SEED)) $(if $(EVAL_SUBSET),--eval-subset $(EVAL_SUBSET)) $(if $(MAX_STEPS),--max-steps $(MAX_STEPS)) $(if $(EVAL_LIMIT),--eval-limit $(EVAL_LIMIT)) $(if $(SET),--set $(SET)) $(_FORCE) $(ARGS)

## ===== Results ==============================================================================
## query             Per-run rows + mean/spread per config from results/raw/<SUITE>.csv.
##   params: SUITE (required), FILTER="resnet50/ bert/" (config substrings, OR), COLS="col1 col2", SUMMARY=1
##   usage:  make query SUITE=stages FILTER=resnet50/ SUMMARY=1
query:
	$(if $(SUITE),,$(error SUITE is required, e.g. make query SUITE=stages))
	$(PY) -m tools.query_results --suite $(SUITE) $(if $(FILTER),--config $(FILTER)) $(if $(COLS),--cols $(COLS)) $(if $(SUMMARY),--summary) $(ARGS)

## query-list        List the result CSVs.
##   usage: make query-list
query-list:
	$(PY) -m tools.query_results --list

## query-cols        List the columns of a suite CSV, optionally filtered by a substring.
##   params: SUITE (required), MATCH=<substring>
##   usage:  make query-cols SUITE=stages MATCH=clock
query-cols:
	$(if $(SUITE),,$(error SUITE is required, e.g. make query-cols SUITE=stages))
	$(PY) -m tools.query_results --suite $(SUITE) --list-cols $(MATCH)

## tables            Summary table + speedup per model for a suite -> results/summary/; with STAGE, only that stage's
##                   step x over the stage it inherits (analysis.tables --stage <MODEL>/<STAGE>).
##   params: SUITE=stages (default) | final_matrix, STAGE=stage1a_workers, MODEL, BASELINE="resnet50/baseline bert/baseline"
##   usage:  make tables STAGE=stage1b_prefetch
tables:
	$(PY) -m analysis.tables --suite $(or $(SUITE),stages) $(if $(filter command line,$(origin STAGE)),--stage $(MODEL)/$(STAGE),$(if $(BASELINE),--baseline $(BASELINE))) $(ARGS)

## plots             Render figures; missing data is skipped.
##   params: GROUPS="machine step1 data final" (default: all groups)
##   usage:  make plots GROUPS=final
plots:
	$(PY) -m analysis.plots $(GROUPS)

## ===== Profiling (tools\capture.bat; read the results in the Nsight GUI, see docs/GUIDE_*.md) =====
## capture           Generic profiling capture for one stage -> results/profiles/<stage>/<model>/<tool>/<stamp>/.
##   params: TOOL=nsys|ncu|pyspy|cold|recompiles|summary|compare (required), MODEL, STAGE, KERNELS=a,b,c (ncu),
##           AGAINST=<stage> (nsys/compare: the capture to compare with; default the nearest ancestor),
##           STEPS, WARMUP_S, SECONDS=30 / REPEATS=3 / CAP_SUITE (cold), RAMMAP=<path to RAMMap.exe> (cold),
##           PROFILE_PATH (summary), NO_WARM_CACHE=1, DRY_RUN=1, FORCE=1
##   usage:  make capture TOOL=nsys MODEL=bert STAGE=stage3c_bf16
capture:
	$(if $(TOOL),,$(error TOOL is required, e.g. make capture TOOL=nsys))
	tools\capture.bat -Tool $(TOOL) -Model $(MODEL) $(if $(filter summary,$(TOOL)),,-Stage $(STAGE)) $(if $(KERNELS),-Kernels $(KERNELS)) $(if $(STEPS),-Steps $(STEPS)) $(if $(WARMUP_S),-WarmupS $(WARMUP_S)) $(if $(SECONDS),-Seconds $(SECONDS)) $(if $(REPEATS),-Repeats $(REPEATS)) $(if $(CAP_SUITE),-Suite $(CAP_SUITE)) $(if $(AGAINST),-Against $(AGAINST)) $(if $(RAMMAP),-RamMap "$(RAMMAP)") $(if $(PROFILE_PATH),-Path "$(PROFILE_PATH)") $(if $(NO_WARM_CACHE),-NoWarmCache) $(if $(DRY_RUN),-DryRun) $(if $(FORCE),-Force) $(ARGS)

## nsys              Nsight Systems timeline of a stage.
##   params: MODEL, STAGE, STEPS=20, WARMUP_S=45, DRY_RUN=1
##   usage:  make nsys STAGE=final
nsys:
	@$(MAKE) --no-print-directory capture TOOL=nsys

## ncu               Nsight Compute on the top kernels of the stage's latest nsys capture (or KERNELS).
##   params: MODEL, STAGE, KERNELS=wgrad_alg0_engine,dgrad_engine, STEPS=3, WARMUP_S=20
##   usage:  make ncu STAGE=baseline KERNELS=wgrad_alg0_engine,CUDAFunctor_add
ncu:
	@$(MAKE) --no-print-directory capture TOOL=ncu

## pyspy             py-spy flamegraph of the training process (CPU side).
##   params: MODEL, STAGE
##   usage:  make pyspy STAGE=baseline
pyspy:
	@$(MAKE) --no-print-directory capture TOOL=pyspy

## cold              Cold-cache BENCHMARK (not a profile); run from an ELEVATED window -> results/raw/step1_cold.csv.
##   params: STAGE, RAMMAP=<path to RAMMap.exe> (default D:\Software\RAMMap\RAMMap.exe), SECONDS, REPEATS
##   usage:  make cold RAMMAP="D:\Software\RAMMap\RAMMap.exe"
cold:
	@$(MAKE) --no-print-directory capture TOOL=cold

## recompiles        Count torch.compile recompiles for a stage (no profiler attached).
##   params: MODEL, STAGE
##   usage:  make recompiles MODEL=bert STAGE=stage5a_dynamic_pad
recompiles:
	@$(MAKE) --no-print-directory capture TOOL=recompiles

## capture-summary   Re-export CSVs + notes.md for an existing capture folder.
##   params: PROFILE_PATH=results\profiles\<stage>\<model>\<tool>\<stamp> (required)
##   usage:  make capture-summary PROFILE_PATH=results\profiles\baseline\resnet50\nsys\20261027-2228
capture-summary:
	$(if $(PROFILE_PATH),,$(error PROFILE_PATH is required))
	@$(MAKE) --no-print-directory capture TOOL=summary

## profile-run       Run the profiled program without a profiler (reproduce a failed capture).
##   params: MODEL / STAGE / CONFIG, STEPS=20, WARMUP_S=60, FORCE=1
##   usage:  make profile-run STAGE=stage4b_compile STEPS=3 WARMUP_S=10
profile-run:
	$(PY) -m tools.profile_run --config "$(CONFIG)" $(if $(STEPS),--steps $(STEPS)) $(if $(WARMUP_S),--warmup-s $(WARMUP_S)) $(_FORCE) $(ARGS)
