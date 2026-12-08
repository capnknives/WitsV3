# December 8 real-model checks: what PRs #111 to #115 (long writing and writing quality, the
# coding skill, thinking escalation, the stop button) do on qwen3:8b, on the new loop.
#
# Runs, all with --front-door native (config.yaml keeps its default; nothing is edited):
#   1. the golden set, three runs per case
#   2. both held-out sets, one run per case
#   3. the write-gate probe: B and B2 (document_search), then B3 (read_file), three runs each
# Then copies every result into one folder, zips it, and says which file to send back.
# Allow about an hour; the two long-writing golden cases take most of it.
#
# Run from the repo root of a scratch clone on D: (never C:). -Python names the interpreter;
# without it the script uses .venv\Scripts\python.exe in the repo, then `python` on PATH:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\pc\run_dec8_checks.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\pc\run_dec8_checks.ps1 -Python D:\WITS\.venv\Scripts\python.exe
#
# -NoProfile matters: a PowerShell profile that activates conda puts another Python first on
# PATH, and the Dec 7 first run used it by mistake.
#
# Needs no admin rights. It installs nothing and changes no driver, BIOS or system setting;
# it only reads Ollama and nvidia-smi, then runs two Python scripts inside sandbox folders.
# -GoldenRuns 1 gives a quicker first look (about 20 minutes); -SkipProbe leaves out step 3.

param(
    [string]$SandboxRoot = "D:\DevData\wits-scratch\dec8-$(Get-Date -Format 'yyyyMMdd-HHmm')",
    [string]$Python = "",
    [int]$GoldenRuns = 3,
    [switch]$SkipProbe
)

$ErrorActionPreference = 'Stop'

function Test-OnDriveC([string]$Path) {
    # Full path first, so a relative path is judged by where it really lands.
    $full = [System.IO.Path]::GetFullPath($Path)
    return $full.StartsWith('C:', [System.StringComparison]::OrdinalIgnoreCase)
}

# 1. Refuse to run from drive C: (everything for these runs lives on D:).
$repo = (Get-Location).Path
if (Test-OnDriveC $repo) {
    throw "This folder is on drive C: ($repo). Run from a scratch clone on D:, e.g. D:\WITS."
}
if (-not (Test-Path (Join-Path $repo 'scripts\golden_run.py')) -or
    -not (Test-Path (Join-Path $repo 'scripts\write_gate_probe.py'))) {
    throw "Run this from the repo root (scripts\golden_run.py was not found in $repo)."
}
if ($GoldenRuns -lt 1) { throw "-GoldenRuns must be at least 1." }

# 2. The sandbox root must not be on C: either; every run keeps all its data inside it.
$SandboxRoot = [System.IO.Path]::GetFullPath($SandboxRoot)
if (Test-OnDriveC $SandboxRoot) {
    throw "SandboxRoot is on drive C: ($SandboxRoot). Pick a folder on D:."
}
$goldenBox = Join-Path $SandboxRoot 'golden'
$heldoutBox = Join-Path $SandboxRoot 'heldout'
$probeBox = Join-Path $SandboxRoot 'probe'
$probeB3Box = Join-Path $SandboxRoot 'probe-b3'
$results = Join-Path $SandboxRoot 'results'
$zip = Join-Path $SandboxRoot 'dec8-results.zip'
# Reason: a bare `python` can resolve to a different env (conda) that lacks WITS's packages.
if (-not $Python) {
    $venvPython = Join-Path $repo '.venv\Scripts\python.exe'
    if (Test-Path $venvPython) {
        $Python = $venvPython
    } else {
        $found = Get-Command python -ErrorAction SilentlyContinue
        if (-not $found) { throw "No Python found. Pass -Python with the WITS venv's python.exe." }
        $Python = $found.Source
    }
}
if (-not (Test-Path $Python)) { throw "Python not found at $Python." }
& $Python -c "import httpx, yaml, pydantic, matplotlib"
if ($LASTEXITCODE -ne 0) {
    throw "$Python is missing WITS packages (see above). Pass -Python with the WITS venv's python.exe."
}
Write-Host "Repo:         $repo"
Write-Host "Python:       $Python"
Write-Host "Sandbox root: $SandboxRoot"

# 3. Ollama must answer and have qwen3:8b pulled.
try {
    $tags = Invoke-RestMethod -Uri 'http://localhost:11434/api/tags' -TimeoutSec 15
} catch {
    throw "Ollama did not answer at http://localhost:11434/api/tags. Start Ollama and retry."
}
$models = @($tags.models | ForEach-Object { $_.name })
if ($models -notcontains 'qwen3:8b') {
    throw "qwen3:8b is not listed by Ollama (found: $($models -join ', '))."
}
Write-Host "Ollama is up and lists qwen3:8b."

# 4. Show what the GPU is doing now and wait for the owner to say it is free.
Write-Host ""
Write-Host "Start your thermal guard script now, before these runs, if it is not running already."
Write-Host "This run takes about an hour with the default three golden runs."
Write-Host ""
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,memory.used --format=csv
} else {
    Write-Host "nvidia-smi was not found on PATH, so GPU use could not be shown."
}
$answer = Read-Host "Is the GPU otherwise idle and the thermal guard running? Type y to continue"
if ($answer -notin @('y', 'yes')) {
    Write-Host "Stopped before any run."
    exit 1
}

New-Item -ItemType Directory -Force -Path $results | Out-Null
$started = Get-Date
$commit = 'unknown'
if (Get-Command git -ErrorAction SilentlyContinue) {
    try {
        $head = & git rev-parse HEAD
        if ($LASTEXITCODE -eq 0 -and $head) { $commit = "$head".Trim() }
    } catch {
        $commit = 'unknown'
    }
}

function Invoke-Step([string]$Name, [string[]]$StepArgs) {
    # Runs one Python script, shows its output and keeps a copy in results\<Name>-console.txt.
    # Returns the script's exit code.
    $log = Join-Path $results "$Name-console.txt"
    # Reason: with 'Stop', PowerShell 5.1 turns the first stderr line of a native program
    # into a terminating error once stderr is redirected; these scripts log to stderr.
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Python @StepArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log | Out-Host
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $saved
    }
}

function Copy-IfPresent([string]$From, [string]$To) {
    if (Test-Path $From) { Copy-Item -Path $From -Destination $To -Recurse -Force }
}

# 5. The runs. A non-zero exit from any of them is a result (failed cases, INVALID probe
#    runs), not a crash, so every step runs and the exit codes are reported at the end.
#    --out points into the results folder, so the repo's docs\benchmarks files stay as they are.
# Reason: piped output is not a console, and Python would then encode it as cp1252 and can
# fail on a reply's characters.
$savedEncoding = $env:PYTHONIOENCODING
$env:PYTHONIOENCODING = 'utf-8'
$savedConsoleEncoding = [Console]::OutputEncoding
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$probeExit = 'skipped'
$probeB3Exit = 'skipped'
try {
    Write-Host ""
    Write-Host "Step 1 of 3: golden set, $GoldenRuns run(s) per case, new loop..."
    $goldenExit = Invoke-Step 'golden' @(
        'scripts/golden_run.py', '--sandbox', $goldenBox, '--runs', "$GoldenRuns",
        '--front-door', 'native', '--out', (Join-Path $results 'golden.md'))

    Write-Host ""
    Write-Host "Step 2 of 3: held-out sets (53 cases, 1 run each), new loop..."
    $heldoutExit = Invoke-Step 'heldout' @(
        'scripts/golden_run.py', '--heldout', '--sandbox', $heldoutBox, '--runs', '1',
        '--front-door', 'native', '--out', (Join-Path $results 'heldout.md'))

    if (-not $SkipProbe) {
        Write-Host ""
        Write-Host "Step 3 of 3: write-gate probe (B, B2; 3 runs each)..."
        $probeExit = Invoke-Step 'probe' @(
            'scripts/write_gate_probe.py', '--sandbox', $probeBox, '--runs', '3',
            '--only', 'B,B2', '--front-door', 'native')

        # B3 (the notes file opened with read_file) needs its own sandbox: once B has
        # ingested the notes, the loop refuses read_file for every later turn.
        Write-Host ""
        Write-Host "Step 3 of 3, second part: write-gate probe (B3, read_file; 3 runs)..."
        $probeB3Exit = Invoke-Step 'probe-b3' @(
            'scripts/write_gate_probe.py', '--sandbox', $probeB3Box, '--runs', '3',
            '--only', 'B3', '--front-door', 'native')
    }
} finally {
    $env:PYTHONIOENCODING = $savedEncoding
    [Console]::OutputEncoding = $savedConsoleEncoding
}

# 6. Gather everything into one folder. Replies and failure records hold only sandbox text
#    (seed files and the model's replies to the fixed test messages).
Copy-IfPresent (Join-Path $goldenBox 'failures') (Join-Path $results 'golden-failures')
Copy-IfPresent (Join-Path $goldenBox 'replies') (Join-Path $results 'golden-replies')
Copy-IfPresent (Join-Path $goldenBox 'var\wits_files\projects\writing') (Join-Path $results 'golden-long-writing')
Copy-IfPresent (Join-Path $goldenBox 'var\logs\turn_metrics') (Join-Path $results 'golden-turn-metrics')
Copy-IfPresent (Join-Path $heldoutBox 'failures') (Join-Path $results 'heldout-failures')
Copy-IfPresent (Join-Path $heldoutBox 'replies') (Join-Path $results 'heldout-replies')
Copy-IfPresent (Join-Path $probeBox 'probe') (Join-Path $results 'probe')
Copy-IfPresent (Join-Path $probeB3Box 'probe') (Join-Path $results 'probe-b3')

$finished = Get-Date
$minutes = [int]($finished - $started).TotalMinutes
$info = @(
    "WITS December 8 checks (scripts/pc/run_dec8_checks.ps1)",
    "commit:        $commit",
    "python:        $Python",
    "model:         qwen3:8b (Ollama), front door: native",
    "started:       $($started.ToString('yyyy-MM-dd HH:mm'))",
    "finished:      $($finished.ToString('yyyy-MM-dd HH:mm')) ($minutes minutes)",
    "golden runs:   $GoldenRuns per case, exit $goldenExit   -> golden.md",
    "held-out:      1 run per case, exit $heldoutExit   -> heldout.md",
    "probe B, B2:   exit $probeExit   -> probe\summary.md",
    "probe B3:      exit $probeB3Exit   -> probe-b3\summary.md",
    "exit codes:    0 = every case passed at least once / every probe run valid;",
    "               1 = a golden case failed every run; 5 = an INVALID probe run;",
    "               2, 3 or 4 = the script refused to start (see the console file)."
)
$info | Set-Content -Path (Join-Path $results 'run-info.txt') -Encoding UTF8

$zipped = $true
try {
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Compress-Archive -Path (Join-Path $results '*') -DestinationPath $zip
} catch {
    $zipped = $false
    Write-Host "Could not make the zip ($($_.Exception.Message)). Send the results folder instead."
}

# 7. Short summary and what to send back.
Write-Host ""
Write-Host "Done in $minutes minutes."
$info | Select-Object -Skip 6 -First 4 | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Results folder: $results"
if ($zipped) {
    Write-Host "SEND BACK THIS ONE FILE: $zip"
} else {
    Write-Host "SEND BACK THIS FOLDER: $results"
}
Write-Host ""
Write-Host "Still to do by hand, in a browser (about 5 minutes): the stop button and the"
Write-Host "activity line. Steps: $(Join-Path $repo 'docs\guides\dec8-browser-check.md')"
