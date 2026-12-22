# Creates .venv (Python 3.12) and installs the packages. Run once, from this folder.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU build; use /whl/cpu without an NVIDIA GPU
.venv\Scripts\python -m pip install -r requirements.txt
# E4 environment (numpy < 2)
if (-not (Test-Path .venv_knapsack)) { py -3.12 -m venv .venv_knapsack }
.venv_knapsack\Scripts\python -m pip install "numpy<2" torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv_knapsack\Scripts\python -m pip install "numpy<2" "pandas>=2,<3" scipy scikit-learn "pytorch-lightning>=2.2" "ortools>=9.8" "cvxpy>=1.4" tqdm
.venv_knapsack\Scripts\python -m pip install --no-deps qpth
