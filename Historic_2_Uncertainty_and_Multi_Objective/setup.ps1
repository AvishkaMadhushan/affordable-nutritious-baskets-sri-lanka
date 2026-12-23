# Creates .venv (Python 3.12) and installs the packages. Run once, from this folder.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
.venv\Scripts\python -m pip install -r requirements.txt
