# py-spy CPU flamegraph of the training process and its DataLoader workers.
#   .\tools\profile_pyspy.ps1 -Config configs/resnet50/r0_naive.toml -Tag baseline
# Shows where host time goes: JPEG decode vs resize/crop vs to-tensor/normalise vs collate vs
# CUDA launch/sync. --subprocesses follows DataLoader worker processes; --native includes C frames.
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [string]$Tag = "baseline",
    [int]$Seconds = 40,
    [int]$Rate = 100
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$name = [IO.Path]::GetFileNameWithoutExtension($Config)
$out = Join-Path $root "results/profiles/$Tag/$name"
New-Item -ItemType Directory -Force $out | Out-Null
$python = Join-Path $root ".venv/Scripts/python.exe"
$pyspy = Join-Path $root ".venv/Scripts/py-spy.exe"
Push-Location $root
try {
    & $pyspy record --subprocesses --native --rate $Rate --duration $Seconds --format flamegraph `
        -o (Join-Path $out "pyspy_flamegraph.svg") -- $python -m tools.profile_run --config $Config --warmup-s ($Seconds + 30) --steps 1
    & $pyspy record --subprocesses --rate $Rate --duration $Seconds --format raw `
        -o (Join-Path $out "pyspy_collapsed.txt") -- $python -m tools.profile_run --config $Config --warmup-s ($Seconds + 30) --steps 1
} finally { Pop-Location }
