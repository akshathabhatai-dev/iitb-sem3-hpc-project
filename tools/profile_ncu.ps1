# Targeted Nsight Compute capture: only the named kernels, only inside the NVTX "profiled" range.
#   .\tools\profile_ncu.ps1 -Config configs/resnet50/r0_naive.toml -Kernels "regex:sgemm|implicit_gemm|bn_fw" -Tag baseline
# Pick -Kernels from the top of the nsys cuda_gpu_kern_sum table. NEVER run --set full on a whole
# step untargeted: ncu replays every kernel many times (hours for a ResNet-50 step).
# ncu locks clocks to base by default: use its numbers for ratios/utilisation, not durations.
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [Parameter(Mandatory = $true)][string]$Kernels,
    [string]$Tag = "baseline",
    [int]$LaunchCount = 6,
    [string]$Set = "full"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$name = [IO.Path]::GetFileNameWithoutExtension($Config)
$out = Join-Path $root "results/profiles/$Tag/$name"
New-Item -ItemType Directory -Force (Join-Path $out "raw") | Out-Null
$ncu = (Get-Command ncu -ErrorAction SilentlyContinue).Source
if (-not $ncu) { $ncu = (Get-ChildItem "C:\Program Files\NVIDIA Corporation" -Recurse -Filter ncu.bat | Select-Object -First 1).FullName }
$python = Join-Path $root ".venv/Scripts/python.exe"
$rep = Join-Path $out "raw/ncu"

Push-Location $root
try {
    & $ncu --nvtx --nvtx-include "profiled/" -k $Kernels --launch-count $LaunchCount --set $Set `
        --target-processes all --force-overwrite -o $rep `
        $python -m tools.profile_run --config $Config --steps 3 --warmup-s 20
    & $ncu --import "$rep.ncu-rep" --csv --page details > (Join-Path $out "ncu_details.csv")
} finally { Pop-Location }
