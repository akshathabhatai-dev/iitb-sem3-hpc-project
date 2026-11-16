<#
.SYNOPSIS
    Profiling captures for one stage: Nsight Systems, Nsight Compute, py-spy, and cold-cache runs.

.DESCRIPTION
    Start it through tools\capture.bat. That works from cmd and from PowerShell, and it bypasses the execution
    policy that blocks .ps1 files on this machine. Walkthroughs: docs\GUIDE_resnet50.md, docs\GUIDE_bert.md.

        tools\capture.bat -Stage baseline -Tool nsys
        tools\capture.bat -Stage baseline -Tool ncu            # lists the top kernels of the stage's latest nsys capture
        tools\capture.bat -Stage baseline -Tool ncu -Kernels wgrad_alg0_engine,CUDAFunctor_add,dgrad_engine
        tools\capture.bat -Stage baseline -Tool pyspy
        tools\capture.bat -Stage baseline -Tool cold -RamMap "D:\Software\RAMMap\RAMMap.exe"
                                                               # elevated window: a cold-cache BENCHMARK, not a profile
        tools\capture.bat -Model bert -Stage stage5a_dynamic_pad -Tool recompiles   # torch.compile recompiles, no profiler
        tools\capture.bat -Tool summary -Path results\profiles\<machine>\baseline\resnet50\nsys\20261025-0938
        tools\capture.bat -Stage stage1a_workers -Tool compare        # what this stage changed vs the previous one
        tools\capture.bat -Stage final -Tool compare -Against baseline
        tools\capture.bat -Model bert -Stage stage3c_bf16 -Tool nsys

    Each capture gets a new folder results\profiles\<machine>\<stage>\<model>\<tool>\<yyyyMMdd-HHmm>\ (<machine> is
    python -m hpc.machine: each machine profiles and compares only its own captures and runs) holding raw\ (the
    reports, git-ignored), the exported CSVs, and notes.md with the numbers filled in. An nsys capture's notes.md
    opens with "Before -> after": the stage's speedup over the stage it inherits (from the stages suite, via
    analysis.tables --stage: valid timing) and its profile numbers next to the nearest earlier stage that has an nsys
    capture (or -Against <stage>), which explain that speedup. -Tool compare prints the same for existing captures.

    The profiled program is always tools\profile_run.py. It runs on the base interpreter through tools\venv_exec.py,
    never through uv run, because the venv's python.exe is only a launcher. It refuses to start when the benchmark
    pre-flight gate fails.

    -DryRun prints every command and runs nothing.
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet("resnet50", "bert")][string]$Model = "resnet50",
    [string]$Stage = "",
    [Parameter(Mandatory = $true)][ValidateSet("nsys", "ncu", "pyspy", "cold", "recompiles", "summary", "compare")][string]$Tool,
    [string]$Against = "",
    [string[]]$Kernels = @(),
    [int]$Steps = 0,
    [int]$WarmupS = 0,
    [int]$Seconds = 30,
    [int]$Repeats = 3,
    [string]$Suite = "",
    [string]$RamMap = "D:\Software\RAMMap\RAMMap.exe",
    [string]$Path = "",
    [switch]$NoWarmCache,
    [switch]$Force,
    [switch]$DryRun,
    # PowerShell passes "-Kernels a,b,c" to a .bat as three arguments; cmd passes one. Both end up in $Kernels.
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest = @()
)

$ErrorActionPreference = "Continue"   # native tools write progress to stderr; failures are checked explicitly
$Root = Split-Path -Parent $PSScriptRoot
$NsysReports = "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_sum,nvtx_gpu_proj_sum,cuda_kern_exec_sum"
$NsysRules = "cuda_api_sync,cuda_memcpy_async,gpu_gaps:gap=100,gpu_time_util:threshold=101"
$UvFallback = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"

$Kernels = @(@($Kernels) + @($Rest) | ForEach-Object { "$_" -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($Steps -le 0) { if ($Tool -eq "ncu") { $Steps = 3 } else { $Steps = 20 } }
if ($WarmupS -le 0) { if ($Tool -eq "ncu") { $WarmupS = 20 } else { $WarmupS = 45 } }

# ------------------------------------------------------------------ helpers

function Format-Arg([string]$a) { if ($a -match '\s') { '"' + $a + '"' } else { $a } }

function Show-Command([string]$exe, [string[]]$argv) {
    $line = (@($exe) + @($argv) | ForEach-Object { Format-Arg $_ }) -join " "
    Write-Host "> $line" -ForegroundColor Cyan
}

function Invoke-Native([string]$exe, [string[]]$argv) {
    Show-Command $exe $argv
    if ($DryRun) { return 0 }
    & $exe @argv | Out-Host
    return $LASTEXITCODE
}

function Get-PyOutput([string]$code) {
    $out = & $script:Uv run python -c $code
    if ($LASTEXITCODE -ne 0) { throw "uv run python -c `"$code`" failed" }
    return "$(@($out)[-1])".Trim()
}

function Get-Machine {
    # this machine's id (hpc.machine): profiles, suite CSVs and comparisons are kept per machine
    if (-not $script:Machine) {
        $out = @(& ".venv\Scripts\python.exe" -m hpc.machine)
        if ($LASTEXITCODE -ne 0 -or -not $out.Count) { throw "python -m hpc.machine failed" }
        $script:Machine = "$($out[-1])".Trim()
    }
    return $script:Machine
}

function Initialize-Tools([switch]$Nsys, [switch]$Ncu) {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { $script:Uv = $cmd.Source }
    elseif (Test-Path $UvFallback) { $script:Uv = $UvFallback }
    else { throw "uv not found (CLAUDE.md lists where winget installs it)" }
    $script:Py = Get-PyOutput "import psutil; print(psutil.Process().exe())"
    if ($Nsys) {
        $script:NsysExe = Get-PyOutput "from hpc.env import find_tool; print(find_tool('nsys'))"
        if (-not (Test-Path $script:NsysExe)) { throw "nsys not found: install Nsight Systems (guide section 1)" }
    }
    if ($Ncu) {
        $n = Get-PyOutput "from hpc.env import find_tool; print(find_tool('ncu'))"
        if ($n -match '\.bat$') {   # ncu.bat only forwards to this exe; calling the exe avoids cmd quoting
            $exe = Join-Path (Split-Path $n) "target\windows-desktop-win7-x64\ncu.exe"
            if (Test-Path $exe) { $n = $exe }
        }
        if (-not (Test-Path $n)) { throw "ncu not found: install Nsight Compute (guide section 1)" }
        $script:NcuExe = $n
    }
}

function Assert-Stage {
    if (-not $Stage) { throw "-Stage is required, e.g. -Stage baseline (a file name in configs\$Model\ without .toml)" }
    $script:Cfg = "configs/$Model/$Stage.toml"
    if (-not (Test-Path $script:Cfg)) {
        $names = (Get-ChildItem "configs\$Model" -Filter *.toml | ForEach-Object { $_.BaseName }) -join ", "
        throw "no config $($script:Cfg). Stages for ${Model}: $names"
    }
}

function New-CaptureDir([string]$tool, [switch]$NoRaw) {
    $dir = "results\profiles\$(Get-Machine)\$Stage\$Model\$tool\$(Get-Date -Format yyyyMMdd-HHmm)"
    if (Test-Path $dir) { $dir = "$dir$(Get-Date -Format ss)" }   # two captures in the same minute
    $make = "$dir\raw"
    if ($NoRaw) { $make = $dir }
    if (-not $DryRun) { New-Item -ItemType Directory -Force $make | Out-Null }
    Write-Host "capture folder: $dir" -ForegroundColor Green
    return $dir
}

function Get-LatestCapture([string]$tool, [string]$mustHave = "", [string]$stageName = $script:Stage) {
    $base = "results\profiles\$(Get-Machine)\$stageName\$Model\$tool"
    if (-not (Test-Path $base)) { return $null }
    $dirs = Get-ChildItem $base -Directory | Where-Object { $_.Name -notmatch "cold" } | Sort-Object Name
    if ($mustHave) { $dirs = $dirs | Where-Object { Test-Path (Join-Path $_.FullName $mustHave) } }
    $last = @($dirs) | Select-Object -Last 1
    if ($last) { return $last.FullName }
    return $null
}

function Get-TargetArgs([int]$nSteps = $script:Steps, [int]$nWarmup = $script:WarmupS) {
    $t = @("tools/venv_exec.py", "-m", "tools.profile_run", "--config", $script:Cfg,
           "--steps", "$nSteps", "--warmup-s", "$nWarmup")
    if ($Force) { $t += "--force" }
    return , $t
}

function Invoke-WarmCache {
    if ($Model -ne "resnet50") { return "n/a (SST-2 is a few MB and always cached)" }
    if ($NoWarmCache) { return "NOT warmed (-NoWarmCache)" }
    $rc = Invoke-Native $script:Uv @("run", "python", "-m", "tools.warm_cache")
    if ($rc -ne 0) { throw "tools.warm_cache failed" }
    return "warm (tools.warm_cache ran just before)"
}

function Get-CommandText {
    $t = "tools\capture.bat -Model $Model -Stage $Stage -Tool $Tool"
    if ($Kernels.Count) { $t += " -Kernels " + ($Kernels -join ",") }
    if ($PSBoundParameters_Script.ContainsKey("Steps")) { $t += " -Steps $Steps" }
    if ($PSBoundParameters_Script.ContainsKey("WarmupS")) { $t += " -WarmupS $WarmupS" }
    if ($Tool -eq "pyspy" -and $PSBoundParameters_Script.ContainsKey("Seconds")) { $t += " -Seconds $Seconds" }
    if ($NoWarmCache) { $t += " -NoWarmCache" }
    if ($Force) { $t += " -Force" }
    return $t
}

function Get-CommitText {
    $sha = (& git rev-parse --short HEAD 2>$null)
    $dirty = (& git status --porcelain 2>$null)
    if ($dirty) { return "$sha (with uncommitted changes)" }
    return "$sha"
}

function Write-Utf8([string]$relPath, [string[]]$lines) {
    $full = [IO.Path]::GetFullPath((Join-Path $Root $relPath))
    [IO.File]::WriteAllText($full, (($lines -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding $false))
    Write-Host "wrote $relPath" -ForegroundColor Green
}

function Get-NotesHeader([string]$cache) {
    $dot = [char]0x00B7   # this file is read as ANSI by PowerShell 5.1, so no literal non-ASCII characters
    $gate = "passed (tools/profile_run.py refuses to start otherwise)"
    if ($Force) { $gate = "SKIPPED with -Force: this capture is NOT evidence" }
    return @(
        "# $Stage $dot $Model $dot $Tool $dot $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
        "",
        "- machine: $(Get-Machine)",
        "- commit: $(Get-CommitText)",
        "- pre-flight: $gate",
        "- cache: $cache",
        "- command: ``$(Get-CommandText)``",
        "- saw: TODO (one or two sentences from the GUI; see the guide's walkthrough)",
        ""
    )
}

# --- numbers from Nsight's own CSV exports

function Num($v) {
    $d = 0.0
    $s = "$v" -replace ",", ""
    if ([double]::TryParse($s, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$d)) { return $d }
    return [double]::NaN
}

function Read-Rows([string]$p) {
    if (-not $p -or -not (Test-Path -LiteralPath $p)) { return @() }
    if ((Get-Item -LiteralPath $p).Length -eq 0) { return @() }   # an analyze rule that found nothing
    return @(Import-Csv -LiteralPath $p)
}

function Find-File([string]$dir, [string]$pattern) {
    $f = Get-ChildItem -LiteralPath $dir -Filter $pattern -File -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { return $f.FullName }
    return $null
}

function Get-Val($rows, [string]$keyCol, [string]$key, [string]$valCol) {
    $row = @($rows | Where-Object { $_.$keyCol -eq $key }) | Select-Object -First 1
    if ($row) { return (Num $row.$valCol) }
    return [double]::NaN
}

function Get-Sum($rows, [string]$col, [scriptblock]$where = { $true }) {
    $s = 0.0
    foreach ($r in @($rows)) {
        if (& $where $r) { $v = Num $r.$col; if (-not [double]::IsNaN($v)) { $s += $v } }
    }
    return $s
}

function Fmt([double]$x, [string]$f = "N0", [string]$unit = "") {
    if ([double]::IsNaN($x) -or [double]::IsInfinity($x)) { return "n/a" }
    return ("{0:$f}" -f $x) + $unit
}

function Pct([double]$a, [double]$b) { if ($b -gt 0) { return (Fmt (100 * $a / $b) "N0" " %") } return "n/a" }

function Get-NsysSummary([string]$dir) {
    $n = @(Read-Rows (Join-Path $dir "nsys_nvtx_sum.csv"))
    $k = @(Read-Rows (Join-Path $dir "nsys_cuda_gpu_kern_sum.csv"))
    if (-not $n.Count -or -not $k.Count) { throw "no nsys CSVs in $dir (nsys_nvtx_sum.csv, nsys_cuda_gpu_kern_sum.csv)" }
    $a = @(Read-Rows (Join-Path $dir "nsys_cuda_api_sum.csv"))
    $ms = @(Read-Rows (Join-Path $dir "nsys_cuda_gpu_mem_size_sum.csv"))
    $mt = @(Read-Rows (Join-Path $dir "nsys_cuda_gpu_mem_time_sum.csv"))
    $p = @(Read-Rows (Join-Path $dir "nsys_nvtx_gpu_proj_sum.csv"))
    $x = @(Read-Rows (Join-Path $dir "nsys_cuda_kern_exec_sum.csv"))
    $g = @(Read-Rows (Find-File $dir "analyze_gpu_gaps*.csv"))
    $u = @(Read-Rows (Find-File $dir "analyze_gpu_time_util*.csv"))

    $nStep = Get-Val $n "Range" ":step" "Instances"
    $stepNs = Get-Val $n "Range" ":step" "Total Time (ns)"
    $loadNs = Get-Val $n "Range" ":load" "Total Time (ns)"
    $profNs = Get-Val $n "Range" ":profiled" "Total Time (ns)"
    $kernNs = Get-Sum $k "Total Time (ns)"
    $sync = Get-Val $a "Name" "cudaStreamSynchronize" "Num Calls"; if ([double]::IsNaN($sync)) { $sync = 0 }
    $launch = Get-Val $a "Name" "cudaLaunchKernel" "Num Calls"
    $launchAvg = Get-Val $a "Name" "cudaLaunchKernel" "Avg (ns)"
    $isH2D = { param($r) $r.Operation -match "Host-to-Device" }
    $h2dMB = Get-Sum $ms "Total (MB)" $isH2D
    $h2dNs = Get-Sum $mt "Total Time (ns)" $isH2D
    $gapNs = Get-Sum $g "Duration (ns)"
    $queueMax = [double]::NaN
    if ($x.Count) { $queueMax = (@($x | ForEach-Object { Num $_."QMax (ns)" }) | Measure-Object -Maximum).Maximum }
    $proj = { param($name) Get-Val $p "Range" $name "Total Proj Time (ns)" }
    $gpuStep = & $proj ":step"; $fwd = & $proj ":fwd"; $opt = & $proj ":opt"; $h2d = & $proj ":h2d"
    # the projection export only lists ranges with GPU work, so a missing row is 0 ms, not unknown: from
    # stage 1b the copy is issued under load (side stream) and h2d has none. load's GPU work is not
    # subtracted: it overlaps compute, so step's projection (busy time, overlap counted once) barely
    # includes it (1b -> 2a: load 3.8 -> 9.2 ms, step 560.0 -> 560.3 ms)
    $loadGpu = & $proj ":load"
    if ([double]::IsNaN($loadGpu)) { $loadGpu = 0.0 }
    if ($p.Count -and [double]::IsNaN($h2d)) { $h2d = 0.0 }
    $bwd = $gpuStep - $fwd - $opt - $h2d
    $cudnnBn = Get-Sum $p "Total Proj Time (ns)" { param($r) $r.Range -match "^cuDNN:.*BatchNormalization" }
    $cudnnOther = Get-Sum $p "Total Proj Time (ns)" { param($r) $r.Range -match "^cuDNN:" -and $r.Range -notmatch "BatchNormalization" }
    $cublas = Get-Sum $p "Total Proj Time (ns)" { param($r) $r.Range -match "^cuBLAS:" }

    $ms1 = { param($ns) Fmt ($ns / $nStep / 1e6) "N0" " ms" }
    $m = [ordered]@{}
    $m["steps profiled"] = Fmt $nStep
    $m["kernels per step"] = Fmt ((Get-Sum $k "Instances") / $nStep)
    $m["GPU busy (kernel time / profiled time)"] = Pct $kernNs $profNs
    if ($u.Count) { $m["GPU utilisation (nsys analyze)"] = (Fmt (Num $u[0]."In-Use (%)") "N1" " %") }
    if ($g.Count) {
        $m["GPU idle gaps >= 100 ms"] = "$($g.Count), mean " + (Fmt ($gapNs / $g.Count / 1e6) "N0" " ms")
    } else { $m["GPU idle gaps >= 100 ms"] = "none" }
    $m["load share (CPU: load / step)"] = (Pct $loadNs $stepNs) + " (load " + (& $ms1 $loadNs) + " of " + (& $ms1 $stepNs) + " per step)"
    $m["cudaStreamSynchronize per step"] = Fmt ($sync / $nStep) "N1"
    $m["kernel launches per step"] = (Fmt ($launch / $nStep)) + ", ~" + (Fmt ($launchAvg / 1e3) "N0" " us") + " of CPU each"
    $m["longest kernel queue wait"] = Fmt ($queueMax / 1e6) "N0" " ms"
    $m["H2D per step"] = (Fmt ($h2dMB / $nStep) "N1" " MB") + " in " + (Fmt ($h2dNs / $nStep / 1e6) "N1" " ms")
    $m["GPU time per step (projected)"] = (& $ms1 $gpuStep) + ": fwd " + (& $ms1 $fwd) + ", bwd ~" + (& $ms1 $bwd) +
        " (step - fwd - opt - h2d), opt " + (& $ms1 $opt) + ", h2d " + (& $ms1 $h2d) +
        ", load (side-stream prefetch, overlapped) " + (& $ms1 $loadGpu)
    if ($cudnnOther -gt 0) { $m["  cuDNN, not BatchNorm (convolutions)"] = (& $ms1 $cudnnOther) + " (" + (Pct $cudnnOther $gpuStep) + ")" }
    if ($cudnnBn -gt 0) { $m["  cuDNN BatchNorm"] = (& $ms1 $cudnnBn) + " (" + (Pct $cudnnBn $gpuStep) + ")" }
    if ($cublas -gt 0) { $m["  cuBLAS (GEMMs)"] = (& $ms1 $cublas) + " (" + (Pct $cublas $gpuStep) + ")" }

    $top = @($k | Select-Object -First 5 | ForEach-Object {
        [pscustomobject]@{ Pct = $_."Time (%)"; PerStep = (Fmt ((Num $_.Instances) / $nStep)); Name = $_.Name }
    })

    # the same numbers unformatted, for Before -> after. Kind "pp": a share, compared as a difference in
    # percentage points; "x": a count or a time, compared as a ratio
    $per = { param($ns) $ns / $nStep / 1e6 }
    $nan = [double]::NaN
    $util = $nan
    if ($u.Count) { $util = Num $u[0]."In-Use (%)" }
    # a missing export (older captures) is "n/a", not 0; an exported but empty gaps file means no gaps
    $gapCount = $nan
    if (Find-File $dir "analyze_gpu_gaps*.csv") { $gapCount = [double]$g.Count }
    if (-not $p.Count) { $cudnnOther = $nan; $cudnnBn = $nan; $cublas = $nan }
    $raw = @(
        [pscustomobject]@{ Name = "load share (CPU: load / step), %"; Value = 100 * $loadNs / $stepNs; Kind = "pp" },
        [pscustomobject]@{ Name = "GPU busy (kernel time / profiled time), %"; Value = 100 * $kernNs / $profNs; Kind = "pp" },
        [pscustomobject]@{ Name = "GPU utilisation (nsys analyze), %"; Value = $util; Kind = "pp" },
        [pscustomobject]@{ Name = "GPU idle gaps >= 100 ms"; Value = $gapCount; Kind = "x" },
        [pscustomobject]@{ Name = "cudaStreamSynchronize per step"; Value = $sync / $nStep; Kind = "x" },
        [pscustomobject]@{ Name = "kernels per step"; Value = (Get-Sum $k "Instances") / $nStep; Kind = "x" },
        [pscustomobject]@{ Name = "H2D MB per step"; Value = $h2dMB / $nStep; Kind = "x" },
        [pscustomobject]@{ Name = "GPU ms per step (projected)"; Value = (& $per $gpuStep); Kind = "x" },
        [pscustomobject]@{ Name = "  forward ms"; Value = (& $per $fwd); Kind = "x" },
        [pscustomobject]@{ Name = "  backward ms (step - fwd - opt - h2d)"; Value = (& $per $bwd); Kind = "x" },
        [pscustomobject]@{ Name = "  optimizer ms"; Value = (& $per $opt); Kind = "x" },
        [pscustomobject]@{ Name = "  cuDNN convolutions ms"; Value = (& $per $cudnnOther); Kind = "x" },
        [pscustomobject]@{ Name = "  cuDNN BatchNorm ms"; Value = (& $per $cudnnBn); Kind = "x" },
        [pscustomobject]@{ Name = "  cuBLAS GEMMs ms"; Value = (& $per $cublas); Kind = "x" }
    )
    return [pscustomobject]@{ Metrics = $m; Top = $top; Raw = $raw }
}

function Get-StageChain([string]$stageName) {
    # the stages this one inherits from, nearest first (configs\<model>\<stage>.toml "inherits" lines;
    # the regex is anchored so a commented-out inherits line is ignored)
    $chain = @()
    $cur = $stageName
    for ($i = 0; $i -lt 50; $i++) {
        $f = "configs\$Model\$cur.toml"
        if (-not (Test-Path $f)) { break }
        $hit = [regex]::Match((Get-Content -Raw $f), '(?m)^\s*inherits\s*=\s*"([^"]+)"')
        if (-not $hit.Success) { break }
        $cur = [IO.Path]::GetFileNameWithoutExtension($hit.Groups[1].Value)
        $chain += $cur
    }
    return , $chain
}

function Get-BeforeAfter([string]$thisDir) {
    # Markdown lines: the stage's speedup from the suite (valid timing), then its profile next to the
    # nearest earlier stage with an nsys capture (explanation only: profiled runs are not speeds)
    $lines = @("## Before -> after", "", "### Speedup (stages suite: repeated, unprofiled runs)", "")
    $sp = @(& $script:Uv run python -m analysis.tables --stage "$Model/$Stage")
    if ($LASTEXITCODE -ne 0 -or -not $sp.Count) {
        $sp = @("(failed; run: uv run python -m analysis.tables --stage $Model/$Stage)")
    }
    $lines += $sp
    $lines += @("", "### Profile next to the previous stage (explains the speedup; never quote it as a speed)", "")
    $prevStage = ""; $prevDir = $null
    if ($Against) {
        $prevStage = $Against
        $prevDir = Get-LatestCapture "nsys" "nsys_cuda_gpu_kern_sum.csv" $Against
        if (-not $prevDir) { return , ($lines + "No nsys capture of ``$Against`` yet.") }
    } else {
        $chain = Get-StageChain $Stage
        if (-not $chain.Count) { return , ($lines + "Stage 0: nothing to compare with.") }
        foreach ($s in $chain) {
            $d = Get-LatestCapture "nsys" "nsys_cuda_gpu_kern_sum.csv" $s
            if ($d) { $prevStage = $s; $prevDir = $d; break }
        }
        if (-not $prevDir) {
            return , ($lines + "No earlier stage ($($chain -join ', ')) has an nsys capture yet.")
        }
    }
    $a = Get-NsysSummary $prevDir
    $b = Get-NsysSummary $thisDir
    $lines += @("Previous: ``$prevStage`` (capture ``$(Split-Path $prevDir -Leaf)``); this: ``$Stage`` (capture ``$(Split-Path $thisDir -Leaf)``).", "",
                "| metric | $prevStage | $Stage | change |", "|---|---|---|---|")
    for ($i = 0; $i -lt $b.Raw.Count; $i++) {
        $x = $a.Raw[$i].Value; $y = $b.Raw[$i].Value
        $change = "n/a"
        $ok = -not ([double]::IsNaN($x) -or [double]::IsNaN($y) -or [double]::IsInfinity($x) -or [double]::IsInfinity($y))
        if ($ok -and $b.Raw[$i].Kind -eq "pp") { $change = ("{0:+0.0;-0.0;0.0} pp" -f ($y - $x)) }
        elseif ($ok -and $x -gt 0) { $change = ("x {0:N2}" -f ($y / $x)) }
        elseif ($ok -and $x -eq 0 -and $y -eq 0) { $change = "same" }
        $lines += "| $($b.Raw[$i].Name.Trim()) | $(Fmt $x 'N1') | $(Fmt $y 'N1') | $change |"
    }
    $lines += @("", "Re-check later: ``tools\capture.bat -Model $Model -Stage $Stage -Tool compare``.")
    return , $lines
}

function Write-NsysSummary($s) {
    Write-Host ""
    Write-Host "Numbers (profiled run: shares and counts only, never speeds)" -ForegroundColor Yellow
    foreach ($e in $s.Metrics.GetEnumerator()) { Write-Host ("  {0,-40} {1}" -f $e.Key, $e.Value) }
    Write-Host "Top kernels (time %, per step):" -ForegroundColor Yellow
    foreach ($t in $s.Top) {
        $name = $t.Name; if ($name.Length -gt 110) { $name = $name.Substring(0, 110) + "..." }
        Write-Host ("  {0,5}%  {1,4}/step  {2}" -f $t.Pct, $t.PerStep, $name)
    }
}

function Split-QuotedCsv([string]$line) { return , ($line.Trim().Trim('"') -split '","') }

function Get-NcuMetrics([string]$rep, $detailLines) {
    $d = @($detailLines | ConvertFrom-Csv)
    $sec = { param($section, $metric)
        $r = @($d | Where-Object { $_."Section Name" -eq $section -and $_."Metric Name" -eq $metric }) | Select-Object -First 1
        if ($r) { Num $r."Metric Value" } else { [double]::NaN } }
    $raw = @(& $script:NcuExe --import $rep --page raw --csv)
    $hdr = Split-QuotedCsv $raw[0]; $val = Split-QuotedCsv $raw[2]
    $get = { param($names) foreach ($nm in $names) { $i = [array]::IndexOf($hdr, $nm); if ($i -ge 0) { return (Num $val[$i]) } }; return [double]::NaN }
    # the "Pipe Utilization (Elapsed Cycles)" chart of Compute Workload Analysis: bars FMA and Tensor (All)
    $tensor = & $get @("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                       "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_elapsed")
    $fma = & $get @("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed",
                    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active")
    $name = "$($d[0].'Kernel Name')"
    return [pscustomobject]@{
        Kernel = $name
        SM = & $sec "GPU Speed Of Light Throughput" "Compute (SM) Throughput"
        Memory = & $sec "GPU Speed Of Light Throughput" "Memory Throughput"
        Tensor = $tensor; FMA = $fma
        Occupancy = & $sec "Occupancy" "Achieved Occupancy"
    }
}

function Write-NcuTable($rows) {
    Write-Host ""
    Write-Host "Per kernel (ncu locks clocks: percentages only, never durations)" -ForegroundColor Yellow
    Write-Host ("  {0,-2} {1,-26} {2,6} {3,8} {4,12} {5,6} {6,10}" -f "#", "regex", "SM %", "Memory %", "Tensor(All)%", "FMA %", "occupancy")
    foreach ($r in $rows) {
        Write-Host ("  {0,-2} {1,-26} {2,6} {3,8} {4,12} {5,6} {6,10}" -f $r.I, $r.Regex, (Fmt $r.SM "N1"), (Fmt $r.Memory "N1"),
            (Fmt $r.Tensor "N1"), (Fmt $r.FMA "N1"), (Fmt $r.Occupancy "N1"))
        $kn = $r.Kernel; if ($kn.Length -gt 100) { $kn = $kn.Substring(0, 100) + "..." }
        Write-Host "     $kn" -ForegroundColor DarkGray
    }
}

# ------------------------------------------------------------------ tools

function Invoke-Nsys {
    Initialize-Tools -Nsys
    $cache = Invoke-WarmCache
    $out = New-CaptureDir "nsys"
    $rep = "$out\raw\nsys"
    $rc = Invoke-Native $script:NsysExe (@("profile", "-t", "cuda,nvtx,cuDNN,cublas", "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop", "--cuda-memory-usage=true", "--gpu-metrics-devices=all", "--force-overwrite=true",
        "-o", $rep, $script:Py) + (Get-TargetArgs))
    if (-not $DryRun -and -not (Test-Path "$rep.nsys-rep")) {
        throw "no report was written (exit $rc). Read the messages above: a pre-flight failure or a crash in the training. Guide section 9."
    }
    [void](Invoke-Native $script:NsysExe @("stats", "--force-export=true", "--format", "csv", "--report", $NsysReports,
        "--output", "$out\nsys", "$rep.nsys-rep"))
    [void](Invoke-Native $script:NsysExe @("analyze", "--format", "csv", "--rule", $NsysRules, "--output", "$out\analyze", "$rep.nsys-rep"))
    if ($DryRun) { return }
    Remove-Item "$out\raw\nsys.sqlite" -ErrorAction SilentlyContinue   # 300-900 MB; the GUI needs only the .nsys-rep

    $s = Get-NsysSummary $out
    Write-NsysSummary $s
    $ba = Get-BeforeAfter $out
    Write-Host ""
    foreach ($l in $ba) { Write-Host $l }
    $notes = Get-NotesHeader $cache
    $notes += $ba
    $notes += @("", "## Numbers (profiled run: shares and counts only, never speeds)", "", "| Metric | Value |", "|---|---|")
    foreach ($e in $s.Metrics.GetEnumerator()) { $notes += "| $($e.Key.Trim()) | $($e.Value) |" }
    $notes += @("", "## Top kernels (pick the Nsight Compute stems from these; guide section 5)", "",
                "| Time % | per step | Kernel |", "|---|---|---|")
    foreach ($t in $s.Top) { $notes += "| $($t.Pct) | $($t.PerStep) | ``$($t.Name -replace '\|', '/')`` |" }
    $notes += @("", "## Screenshots", "", "- [ ] ``timeline_2steps.png``",
                "- [ ] the stage view from guide section 6 (baseline: ``load_gap.png``)", "- [ ] ``kernels_top10.png``")
    Write-Utf8 "$out\notes.md" $notes
    Write-Host ""
    Write-Host "Next: open $rep.nsys-rep in Nsight Systems (guide section 4, steps 3-6)." -ForegroundColor Green
}

function Show-TopKernels {
    $dir = Get-LatestCapture "nsys" "nsys_cuda_gpu_kern_sum.csv"
    if (-not $dir) { throw "no Nsight Systems capture for $Model/$Stage yet: run -Tool nsys first" }
    $k = @(Read-Rows (Join-Path $dir "nsys_cuda_gpu_kern_sum.csv"))
    $nStep = Get-Val (Read-Rows (Join-Path $dir "nsys_nvtx_sum.csv")) "Range" ":step" "Instances"
    Write-Host "Top kernels of $dir :" -ForegroundColor Yellow
    foreach ($r in @($k | Select-Object -First 5)) {
        $name = $r.Name; if ($name.Length -gt 150) { $name = $name.Substring(0, 150) + "..." }
        Write-Host ("  {0,5}%  {1,4}/step  {2}" -f $r."Time (%)", (Fmt ((Num $r.Instances) / $nStep)), $name)
    }
    Write-Host ""
    Write-Host "Pick a distinctive stem per kernel: letters, digits and _ only. Leave out tile sizes and layouts (128x64, _nn)."
    Write-Host "Templated kernels: take the part that names the operation, e.g. CUDAFunctor_add, not vectorized_elementwise_kernel."
    Write-Host "Then: tools\capture.bat -Model $Model -Stage $Stage -Tool ncu -Kernels stem1,stem2,stem3" -ForegroundColor Green
}

function Invoke-Ncu {
    if (-not $Kernels.Count) { Show-TopKernels; return }
    Initialize-Tools -Ncu
    $cache = Invoke-WarmCache
    $out = New-CaptureDir "ncu"
    $rows = @()
    $i = 1
    foreach ($kname in $Kernels) {
        $rep = "$out\raw\ncu_$i"
        [void](Invoke-Native $script:NcuExe (@("--profile-from-start", "off", "--kernel-name-base", "demangled",
            "-k", "regex:$kname", "--launch-count", "1", "--set", "full", "--target-processes", "all",
            "--force-overwrite", "-o", $rep, $script:Py) + (Get-TargetArgs)))
        if ($DryRun) {
            Show-Command $script:NcuExe @("--import", "$rep.ncu-repz", "--page", "details", "--csv")
            $i++; continue
        }
        $file = Get-ChildItem "$out\raw" -Filter "ncu_$i.ncu-rep*" -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $file) {
            Write-Warning "no report for '$kname': no kernel matched (ncu printed the names it saw above), or ERR_NVGPUCTRPERM (guide section 1)."
            $rows += [pscustomobject]@{ I = $i; Regex = $kname; Kernel = "(no kernel matched)"; SM = [double]::NaN;
                Memory = [double]::NaN; Tensor = [double]::NaN; FMA = [double]::NaN; Occupancy = [double]::NaN }
            $i++; continue
        }
        $det = @(& $script:NcuExe --import $file.FullName --page details --csv)
        $det | Out-File -Encoding utf8 "$out\ncu_details_$i.csv"
        $m = Get-NcuMetrics $file.FullName $det
        $m | Add-Member -NotePropertyName I -NotePropertyValue $i
        $m | Add-Member -NotePropertyName Regex -NotePropertyValue $kname
        $rows += $m
        $i++
    }
    if ($DryRun) { return }
    Write-NcuTable $rows
    $notes = Get-NotesHeader $cache
    $notes += @("## Per kernel (percentages only: ncu locks the clocks)", "",
                "| # | regex | SM % | Memory % | Tensor (All) % | FMA % | achieved occupancy % | kernel |",
                "|---|---|---|---|---|---|---|---|")
    foreach ($r in $rows) {
        $notes += "| $($r.I) | ``$($r.Regex)`` | $(Fmt $r.SM 'N1') | $(Fmt $r.Memory 'N1') | $(Fmt $r.Tensor 'N1') | $(Fmt $r.FMA 'N1') | $(Fmt $r.Occupancy 'N1') | ``$($r.Kernel -replace '\|', '/')`` |"
    }
    $notes += @("", "Tensor (All) and FMA are the bars of *Compute Workload Analysis -> Pipe Utilization (Elapsed Cycles)*.", "",
                "## Screenshots (per kernel i)", "", "- [ ] ``sol_<i>.png``", "- [ ] ``roofline_<i>.png``", "- [ ] ``pipes_<i>.png``")
    Write-Utf8 "$out\notes.md" $notes
    Write-Host ""
    Write-Host "Next: open $out\raw\ncu_1.ncu-repz in Nsight Compute (guide section 5, steps 3-7)." -ForegroundColor Green
}

function Invoke-PySpy {
    Initialize-Tools
    $cache = Invoke-WarmCache
    $out = New-CaptureDir "pyspy"
    $spy = Join-Path $Root ".venv\Scripts\py-spy.exe"
    $target = Get-TargetArgs -nSteps 1 -nWarmup ($WarmupS + $Seconds + 30)   # keeps training until py-spy is done
    $spyArgs = @("record", "--pid", "<pid>", "--subprocesses", "--rate", "100", "--duration", "$Seconds",
                 "--format", "flamegraph", "-o", "$out\flamegraph.svg")
    Show-Command $script:Py $target
    if ($DryRun) { Show-Command $spy $spyArgs; return }
    $proc = Start-Process -FilePath $script:Py -ArgumentList $target -PassThru -NoNewWindow
    $null = $proc.Handle   # keeps ExitCode readable after the process ends (PowerShell 5.1)
    Write-Host "training started (pid $($proc.Id)); py-spy attaches in $WarmupS s, once the run is steady" -ForegroundColor Green
    Start-Sleep -Seconds $WarmupS
    if ($proc.HasExited) { throw "the training exited before py-spy attached (exit $($proc.ExitCode)). Read its messages above." }
    $spyArgs[2] = "$($proc.Id)"
    [void](Invoke-Native $spy $spyArgs)
    $proc.WaitForExit()
    $notes = Get-NotesHeader $cache
    $notes += @("## Flamegraph", "", "``flamegraph.svg``: open it in a browser (click to zoom, Ctrl+F to search).", "",
                "- share of samples in decode / crop+resize / to-tensor / normalise: TODO")
    Write-Utf8 "$out\notes.md" $notes
}

function Invoke-Cold {
    if ($Model -ne "resnet50") { throw "cold-cache runs are for ResNet-50 only: SST-2 always sits in RAM" }
    $suiteName = $Suite
    if (-not $suiteName) { if ($Stage -eq "baseline") { $suiteName = "step1_cold" } else { $suiteName = "step2_cold" } }
    $principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
    $isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $isAdmin -and -not $DryRun) {
        throw "run this from an elevated (Administrator) window: RAMMap needs admin rights to empty the file cache"
    }
    if (-not (Test-Path $RamMap) -and -not $DryRun) { throw "RAMMap not found at $RamMap (pass -RamMap <path>)" }
    $venvPy = ".venv\Scripts\python.exe"   # nothing profiles this run, so the venv launcher is fine
    # The data stays in results\raw\<machine> (suite CSV + runs\<run_id>\, where analysis and query_results read
    # it); the capture folder only holds notes.md, so the stage's profiles folder lists this run too.
    $out = New-CaptureDir "cold" -NoRaw
    Write-Host "cold-cache BENCHMARK: $Repeats repeats of $($script:Cfg) -> results\raw\$(Get-Machine)\$suiteName.csv" -ForegroundColor Green
    $start = Get-Date
    $status = "incomplete (stopped before the last repeat)"
    try {
        for ($r = 0; $r -lt $Repeats; $r++) {
            Show-Command $RamMap @("-AcceptEula", "-Et")
            if (-not $DryRun) {
                Start-Process -FilePath $RamMap -ArgumentList "-AcceptEula", "-Et" -Wait   # = Empty -> Empty Standby List
                Start-Sleep -Seconds 5
            }
            $a = @("-m", "hpc.train", "--config", $script:Cfg, "--mode", "bench", "--suite", $suiteName,
                   "--repeat", "$r", "--set", "run.cache_state=cold")
            if ($Force) { $a += "--force" }
            $rc = Invoke-Native $venvPy $a
            if ($rc -ne 0) { $status = "FAILED at repeat $r (exit $rc)"; throw "repeat $r failed (exit $rc)" }
        }
        $status = "complete ($Repeats repeats)"
    }
    finally {
        Write-ColdNotes $out $suiteName $start $status $venvPy
    }
}

function Write-ColdNotes([string]$out, [string]$suiteName, [datetime]$start, [string]$status, [string]$venvPy) {
    $t = @("-m", "analysis.tables", "--suite", $suiteName)
    $q = @("-m", "tools.query_results", "--suite", $suiteName, "--config", "$Model/$Stage", "--summary")
    Show-Command $venvPy $t
    Show-Command $venvPy $q
    if ($DryRun) { return }
    $table = @(& $venvPy @t)   # a markdown table: printed here and pasted into notes.md as is
    $table | Out-Host
    $runs = @(Get-ChildItem "results\raw\$(Get-Machine)\runs" -Directory -Filter "$Stage-r*" -ErrorAction SilentlyContinue |
              Where-Object { $_.CreationTime -ge $start } | Sort-Object Name | ForEach-Object { $_.Name })
    $summary = @(& $venvPy @q)
    $dot = [char]0x00B7   # this file is read as ANSI by PowerShell 5.1, so no literal non-ASCII characters
    $gate = "passed (hpc.train refuses to run a benchmark otherwise)"
    if ($Force) { $gate = "SKIPPED with -Force: these rows are NOT evidence" }
    $notes = @(
        "# $Stage $dot $Model $dot cold $dot $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
        "",
        "Cold-cache BENCHMARK (timing, not a profile). The data is in ``results/raw/$(Get-Machine)/$suiteName.csv``; this file only points to it.",
        "",
        "- machine: $(Get-Machine)",
        "- commit: $(Get-CommitText)",
        "- pre-flight: $gate",
        "- status: $status",
        "- command: ``$(Get-CommandText)``",
        "- before each repeat: ``$RamMap -AcceptEula -Et`` (Empty Standby List), 5 s pause, then ``hpc.train --mode bench --set run.cache_state=cold``",
        "- suite: ``$suiteName`` -> ``results/raw/$(Get-Machine)/$suiteName.csv``",
        "",
        "## Runs (``results/raw/$(Get-Machine)/runs/<run_id>/``)",
        ""
    )
    if ($runs.Count -eq 0) { $notes += "- none found" } else { $notes += @($runs | ForEach-Object { "- ``$_``" }) }
    $notes += @("", "## Table (``analysis.tables --suite $suiteName``, all rows in the suite)", "")
    $notes += $table
    $notes += @("", "## Summary (all ``$Stage`` rows in ``$suiteName``, including earlier runs)", "",
                "``uv run python -m tools.query_results --suite $suiteName --config $Model/$Stage``", "", '```')
    $notes += $summary
    $notes += @('```', "")
    Write-Utf8 "$out\notes.md" $notes
}

function Invoke-Recompiles {
    # No profiler: the same profiling target with PyTorch's recompile log on (TORCH_LOGS goes to stderr).
    Initialize-Tools
    $out = New-CaptureDir "recompiles"
    $target = Get-TargetArgs
    Write-Host "> (environment) TORCH_LOGS=recompiles" -ForegroundColor Cyan
    Show-Command $script:Py $target
    if ($DryRun) { return }
    Write-Host "training with the recompile log on (~1-2 min, output is collected, not shown)..." -ForegroundColor Green
    $env:TORCH_LOGS = "recompiles"
    $lines = @(& $script:Py @target 2>&1 | ForEach-Object { "$_" })
    $rc = $LASTEXITCODE
    Remove-Item Env:TORCH_LOGS -ErrorAction SilentlyContinue
    Write-Utf8 "$out\log.txt" $lines
    if ($rc -ne 0) { throw "the training failed (exit $rc); its output is in $out\log.txt" }
    $hits = @($lines | Where-Object { $_ -match "Recompiling" })
    Write-Utf8 "$out\recompiles.txt" $hits
    Write-Host ""
    Write-Host "recompiles during warmup + $Steps steps: $($hits.Count)" -ForegroundColor Yellow
    foreach ($h in ($hits | Select-Object -First 10)) { Write-Host "  $h" }
    $notes = Get-NotesHeader "n/a"
    $notes += @("## Recompiles", "", "- count over warmup + $Steps steps: $($hits.Count) (``recompiles.txt``; full output in ``log.txt``)",
                "- any after the warmup (in the profiled steps)? TODO: check the last lines of ``log.txt``")
    Write-Utf8 "$out\notes.md" $notes
}

function Invoke-Compare {
    # no profiler: Before -> after for the stage's latest nsys capture (speedup from the suite + profile deltas)
    Initialize-Tools
    $dir = Get-LatestCapture "nsys" "nsys_cuda_gpu_kern_sum.csv"
    if (-not $dir) { throw "no nsys capture for $Model/$Stage yet: run -Tool nsys first" }
    Write-Host "this stage: $dir" -ForegroundColor Green
    $body = Get-BeforeAfter $dir
    foreach ($l in $body) { Write-Host $l }
    if ($DryRun) { return }
    # written next to the capture's notes.md: compare.md, or compare_vs_<stage>.md with -Against
    $name = "compare.md"; if ($Against) { $name = "compare_vs_$Against.md" }
    $head = @("# $Stage vs previous stage, $Model (compare)", "",
              "- machine: $(Get-Machine)", "- written: $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
              "- command: ``tools\capture.bat -Model $Model -Stage $Stage -Tool compare$(if ($Against) { " -Against $Against" })``", "")
    $full = Join-Path $dir $name
    [IO.File]::WriteAllText($full, ((@($head) + @($body)) -join "`n") + "`n", (New-Object System.Text.UTF8Encoding $false))
    Write-Host "wrote $full" -ForegroundColor Green
}

function Invoke-Summary {
    $dir = $Path
    if (-not $dir) {
        if (-not $Stage) { throw "-Tool summary needs -Path <capture folder>, or -Stage to use that stage's latest nsys capture" }
        $dir = Get-LatestCapture "nsys" "nsys_cuda_gpu_kern_sum.csv"
        if (-not $dir) { throw "no nsys capture for $Model/$Stage" }
    }
    if (-not (Test-Path $dir)) { throw "no folder $dir" }
    Write-Host "summary of $dir" -ForegroundColor Green
    if (Test-Path (Join-Path $dir "nsys_cuda_gpu_kern_sum.csv")) { Write-NsysSummary (Get-NsysSummary $dir); return }
    $reps = @(Get-ChildItem (Join-Path $dir "raw") -Filter "ncu_*.ncu-rep*" -ErrorAction SilentlyContinue | Sort-Object Name)
    if (-not $reps.Count) { throw "neither nsys CSVs nor ncu reports in $dir" }
    Initialize-Tools -Ncu
    $rows = @()
    foreach ($f in $reps) {
        $m = Get-NcuMetrics $f.FullName @(& $script:NcuExe --import $f.FullName --page details --csv)
        $m | Add-Member -NotePropertyName I -NotePropertyValue ($f.BaseName -replace "^ncu_", "")
        $m | Add-Member -NotePropertyName Regex -NotePropertyValue "-"
        $rows += $m
    }
    Write-NcuTable $rows
}

# ------------------------------------------------------------------ main

$PSBoundParameters_Script = $PSBoundParameters
Push-Location $Root
$exitCode = 0
try {
    if ($Rest.Count -and $Tool -ne "ncu") { throw "unexpected arguments: $($Rest -join ' ')" }
    if ($DryRun) { Write-Host "DRY RUN: commands are printed, nothing runs" -ForegroundColor Yellow }
    switch ($Tool) {
        "summary" { Invoke-Summary }
        "compare" { Assert-Stage; Invoke-Compare }
        "cold" { Assert-Stage; Invoke-Cold }
        "nsys" { Assert-Stage; Invoke-Nsys }
        "ncu" { Assert-Stage; Invoke-Ncu }
        "pyspy" { Assert-Stage; Invoke-PySpy }
        "recompiles" { Assert-Stage; Invoke-Recompiles }
    }
} catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    $exitCode = 1
} finally {
    Pop-Location
}
exit $exitCode
