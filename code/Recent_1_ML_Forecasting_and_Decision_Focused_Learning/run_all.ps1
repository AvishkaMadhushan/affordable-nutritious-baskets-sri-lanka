# Runs every script in order and rewrites outputs/. Run setup.ps1 first.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot 'src')
$env:PYTHONIOENCODING = 'utf-8'
function Invoke-Step($py, $script) {
    Write-Host ">>> $script"
    & $py -X utf8 $script
    if ($LASTEXITCODE -ne 0) { throw "$script failed" }
}
Invoke-Step '..\.venv\Scripts\python' 'basket.py'
Invoke-Step '..\.venv\Scripts\python' 'e1_monthly_forecasting.py'
Invoke-Step '..\.venv\Scripts\python' 'e2_ranaweera_vegetables.py'
Invoke-Step '..\.venv\Scripts\python' 'e3_dfl_basket.py'
Invoke-Step '..\.venv_knapsack\Scripts\python' 'e4_predopt_knapsack.py'
Invoke-Step '..\.venv\Scripts\python' 'e5_analysis.py'
Write-Host 'All scripts finished. Results are in outputs/.'
