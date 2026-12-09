param([switch]$Quick)
$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectPath
try {
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
    }
    & .venv/Scripts/python.exe -m pip install -e .
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    if ($Quick) { & .venv/Scripts/python.exe -m pendulum_lab.cli run --quick --out results/quick }
    else { & .venv/Scripts/python.exe -m pendulum_lab.cli run --out results/full }
    if ($LASTEXITCODE -ne 0) { throw 'Experiment failed' }
} finally { Pop-Location }
