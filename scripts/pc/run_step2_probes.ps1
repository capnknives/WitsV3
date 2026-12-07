# Step 2 real-model runs: the held-out golden sets, then the write-gate probe (B, B2, B3).
#
# Run from the repo root of a scratch clone on D: (never C:). -Python names the interpreter;
# without it the script uses .venv\Scripts\python.exe in the repo, then `python` on PATH:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\pc\run_step2_probes.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\pc\run_step2_probes.ps1 -Python D:\WITS\.venv\Scripts\python.exe
#
# -NoProfile matters: a PowerShell profile that activates conda puts another Python first on
# PATH, and the Dec 7 first run used it by mistake.
#
# Needs no admin rights. It installs nothing and changes no driver, BIOS or system setting;
# it only reads Ollama and nvidia-smi, then runs two Python scripts inside sandbox folders.

param(
    [string]$SandboxRoot = "D:\DevData\wits-scratch\step2-$(Get-Date -Format 'yyyyMMdd-HHmm')",
    [string]$Python = ""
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

# 2. The sandbox root must not be on C: either; both runs keep all their data inside it.
$SandboxRoot = [System.IO.Path]::GetFullPath($SandboxRoot)
if (Test-OnDriveC $SandboxRoot) {
    throw "SandboxRoot is on drive C: ($SandboxRoot). Pick a folder on D:."
}
$heldoutBox = Join-Path $SandboxRoot 'heldout'
$probeBox = Join-Path $SandboxRoot 'probe'
$probeB3Box = Join-Path $SandboxRoot 'probe-b3'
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

# 5. The two runs. A non-zero exit from either is a result (failed cases, INVALID probe
#    runs), not a crash, so both always run and their exit codes are reported at the end.
Write-Host ""
Write-Host "Held-out golden run (both held-out files, 1 run each)..."
& $Python scripts/golden_run.py --heldout --sandbox $heldoutBox --runs 1
$heldoutExit = $LASTEXITCODE

Write-Host ""
Write-Host "Write-gate probe (B, B2; 3 runs each)..."
& $Python scripts/write_gate_probe.py --sandbox $probeBox --runs 3 --only B,B2
$probeExit = $LASTEXITCODE

# B3 (the notes file opened with read_file) needs its own sandbox: once B has ingested the
# notes, the loop refuses read_file for every later turn.
Write-Host ""
Write-Host "Write-gate probe (B3, read_file; 3 runs)..."
& $Python scripts/write_gate_probe.py --sandbox $probeB3Box --runs 3 --only B3
$probeB3Exit = $LASTEXITCODE

# 6. Where the two summaries are.
Write-Host ""
Write-Host "Held-out summary (exit $heldoutExit): $(Join-Path $repo 'docs\benchmarks\heldout.md')"
Write-Host "  failure details, if any: $(Join-Path $heldoutBox 'failures')"
Write-Host "Probe summary (exit $probeExit):    $(Join-Path $probeBox 'probe\summary.md')"
Write-Host "B3 summary (exit $probeB3Exit):       $(Join-Path $probeB3Box 'probe\summary.md')"
