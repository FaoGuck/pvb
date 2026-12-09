# pull_run.ps1 - pull ONE cloud workflow's outputs, without listing the Bucket tree (PVB 2026-12-09).
# Every task writes out/logs/<workflow_id>_<task>.collected.txt = exact list of files it uploaded
# (paths relative to the container ROOT = relative to the Bucket prefix pvb/ = relative to local proj_PVB\).
# Step 1: get only out/logs/<workflow_id>_* (one directory listing).
# Step 2: for every line of every collected.txt -> one WinSCP "get" (no directory listing at all).
# Usage: pull_results.bat              -> every run not pulled yet (state: out/logs/_pull_done.txt); lists only out/logs
#        pull_run.bat <workflow_id> [<workflow_id> ...] [full]   -> just these runs
#   default: skip *.npz *.npy *.h5 *.pt *.safetensors, raw/ and models/  (same rule as pull_results.bat)
#   full   : skip only *.npz and raw/
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Args0)
$ErrorActionPreference = "Stop"
$full = $Args0 -contains "full"
$ids = @($Args0 | Where-Object { $_ -and $_ -ne "full" })
$newMode = ($ids.Count -eq 0)      # no id -> every run whose collected.txt has not been processed yet (out/logs/_pull_done.txt)

$ROOT = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path          # ...\proj_PVB
$SITE = "$env:USERPROFILE\Desktop/s2r-bucket"
$REMOTE = "/tenant-vww8n20rmcahx6ur-20260904-1fbu/pvb"
$WINSCP = @("${env:ProgramFiles(x86)}\WinSCP\WinSCP.com", "$env:ProgramFiles\WinSCP\WinSCP.com",
            "$env:LOCALAPPDATA\Programs\WinSCP\WinSCP.com", "D:\Apps\WinSCP\WinSCP\WinSCP.com") |
          Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $WINSCP) { Write-Host "WinSCP.com not found"; exit 1 }
$logs = Join-Path $ROOT "out\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$utf8 = New-Object System.Text.UTF8Encoding($true)

function Invoke-WinSCP([string[]]$lines, [string]$tag) {
    $scr = Join-Path $env:TEMP "pvb_pull_$tag.txt"
    $all = @("option batch continue", "option confirm off", "option reconnecttime 120", "open `"$SITE`" -timeout=60") + $lines + @("exit")
    [IO.File]::WriteAllLines($scr, $all, $utf8)
    $log = Join-Path $logs "winscp_pullrun_$tag.log"
    if (Test-Path $log) { Remove-Item $log }
    & $WINSCP /log="$log" /loglevel=0 /script="$scr" | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "WinSCP FAILED (exit code $LASTEXITCODE): see $log"; exit 1 }
    return $log
}

# ---- step 1: logs / meta / collected lists of these workflows
$state = Join-Path $logs "_pull_done.txt"
if ($newMode) {
    # first use: everything already on disk was pulled by earlier full syncs -> mark as done
    if (-not (Test-Path $state)) {
        $init = @(Get-ChildItem $logs -Filter "*.collected.txt" | ForEach-Object { $_.Name })
        [IO.File]::WriteAllLines($state, $init, $utf8)
        Write-Host "initialised $state with $($init.Count) runs already on disk"
    }
    # only the out/logs directory itself is listed (subfolders excluded), not the whole tree
    Invoke-WinSCP @("synchronize local -filemask=`"*.collected.txt; *.meta.txt | */`" `"$logs`" `"$REMOTE/out/logs`"") "logs" | Out-Null
    $done = @{}; Get-Content $state -Encoding UTF8 | ForEach-Object { $done[$_.Trim()] = 1 }
    $lists = @(Get-ChildItem $logs -Filter "*.collected.txt" | Where-Object { -not $done.ContainsKey($_.Name) })
    if ($lists.Count -eq 0) { Write-Host "PULL OK: no new runs since last pull"; exit 0 }
} else {
    $l1 = foreach ($id in $ids) { "get -filemask=`"$id`_*`" `"$REMOTE/out/logs/*`" `"$logs\`"" }
    Invoke-WinSCP $l1 "logs" | Out-Null
    $lists = @(foreach ($id in $ids) { Get-ChildItem $logs -Filter "$id`_*.collected.txt" -ErrorAction SilentlyContinue })
    if ($lists.Count -eq 0) { Write-Host "No collected.txt for: $($ids -join ', ')  (workflow still running, or id wrong?)"; exit 1 }
}

# ---- step 2: exact files
$skip = if ($full) { '(^|/)raw/|\.npz$|\.filepart$' } else { '(^|/)raw/|(^|/)models/|\.(npz|npy|h5|pt|safetensors|filepart)$' }
$want = @(); $skipped = 0
foreach ($f in $lists) {
    foreach ($p in (Get-Content $f.FullName -Encoding UTF8)) {
        $p = $p.Trim()
        if ($p -eq "" -or $p.StartsWith("/") -or $p.Contains("..")) { continue }
        if ($p -match $skip) { $skipped++; continue }
        $want += $p
    }
}
$want = @($want | Sort-Object -Unique)
Write-Host ("lists: " + ($lists.Name -join ", "))
Write-Host "files to get: $($want.Count)   skipped by mask (npz / raw / big binaries): $skipped"
$l2 = foreach ($p in $want) {
    $loc = Join-Path $ROOT ($p -replace '/', '\')
    New-Item -ItemType Directory -Force (Split-Path $loc) | Out-Null
    "get `"$REMOTE/$p`" `"$loc`""
}
$log2 = if ($l2) { Invoke-WinSCP $l2 "files" } else { $null }

# ---- check: every wanted file exists locally
$miss = @($want | Where-Object { -not (Test-Path (Join-Path $ROOT ($_ -replace '/', '\'))) })
if ($miss.Count -eq 0) {
    if ($newMode) { [IO.File]::AppendAllLines($state, [string[]]@($lists | ForEach-Object { $_.Name }), $utf8) }
    Write-Host "PULL OK ($($want.Count) files from $($lists.Count) task(s))"
}
else {
    Write-Host "PULL INCOMPLETE: $($miss.Count) files missing (run again; log $log2):"
    $miss | Select-Object -First 20 | ForEach-Object { Write-Host "  $_" }
    exit 1
}
