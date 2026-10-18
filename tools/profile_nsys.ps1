# Nsight Systems capture of ~20 steady-state steps + summary tables.
#   .\tools\profile_nsys.ps1 -Config configs/resnet50/r0_naive.toml -Tag baseline
# Timeline: open results/profiles/<Tag>/<config>/raw/nsys.nsys-rep in the Nsight Systems GUI.
# Tables (committed): results/profiles/<Tag>/<config>/nsys_*.csv
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [string]$Tag = "baseline",
    [int]$Steps = 20,
    [int]$WarmupS = 60,
    [switch]$GpuMetrics
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$name = [IO.Path]::GetFileNameWithoutExtension($Config)
$out = Join-Path $root "results/profiles/$Tag/$name"
New-Item -ItemType Directory -Force (Join-Path $out "raw") | Out-Null
$nsys = (Get-Command nsys -ErrorAction SilentlyContinue).Source
if (-not $nsys) { $nsys = (Get-ChildItem "C:\Program Files\NVIDIA Corporation" -Recurse -Filter nsys.exe | Select-Object -First 1).FullName }
$python = Join-Path $root ".venv/Scripts/python.exe"

$nsysArgs = @("profile", "-t", "cuda,nvtx,cudnn,cublas", "--capture-range=cudaProfilerApi",
          "--capture-range-end=stop", "--cuda-memory-usage=true", "--force-overwrite=true",
          "-o", (Join-Path $out "raw/nsys"))
if ($GpuMetrics) { $nsysArgs += "--gpu-metrics-devices=all" }
Push-Location $root
try {
    & $nsys @nsysArgs $python -m tools.profile_run --config $Config --steps $Steps --warmup-s $WarmupS
    & $nsys stats --force-export=true --format csv `
        --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_sum `
        --output (Join-Path $out "nsys") (Join-Path $out "raw/nsys.nsys-rep")
} finally { Pop-Location }
