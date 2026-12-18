# Runs every script in order and rewrites outputs/. Run setup.ps1 first.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot 'src')
$env:PYTHONIOENCODING = 'utf-8'
function Invoke-Step($py, $script) {
    Write-Host ">>> $script"
    & $py -X utf8 $script
    if ($LASTEXITCODE -ne 0) { throw "$script failed" }
}
Invoke-Step '..\.venv\Scripts\python' 'h1_stigler.py'
Invoke-Step '..\.venv\Scripts\python' 'h1_srilanka.py'
Invoke-Step '..\.venv\Scripts\python' 'figures.py'
Write-Host 'All scripts finished. Results are in outputs/.'
