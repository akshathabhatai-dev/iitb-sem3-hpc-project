# Stall ladder S3 / storage tier "cold NVMe": flush the Windows standby list, then benchmark.
# Must run from an ELEVATED PowerShell (RAMMap needs admin to empty the standby list).
#   .\tools\cold_cache_run.ps1 -Config configs/resnet50/r0_naive.toml -RamMap C:\Tools\RAMMap\RAMMap64.exe
# With 64 GB RAM all of Food-101 (5 GB) stays in the page cache after one pass, so without this
# flush every "disk" measurement silently becomes a RAM measurement.
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [Parameter(Mandatory = $true)][string]$RamMap,
    [string]$Suite = "step1_cold",
    [int]$Repeats = 3
)
$ErrorActionPreference = "Stop"
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { throw "Run this from an elevated (Administrator) PowerShell." }
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv/Scripts/python.exe"
Push-Location $root
try {
    for ($r = 0; $r -lt $Repeats; $r++) {
        & $RamMap -AcceptEula -Et          # empty the standby list (file cache)
        Start-Sleep -Seconds 5
        & $python -m hpc.train --config $Config --mode bench --suite $Suite --repeat $r --set run.cache_state=cold
    }
} finally { Pop-Location }
