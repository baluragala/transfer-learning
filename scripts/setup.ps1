# Transfer Learning — one-shot environment setup (Windows PowerShell)
$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "==> Creating virtual environment in .venv"
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

Write-Host "==> Installing dependencies (torch is ~2 GB, this takes a few minutes)"
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install jupyterlab ipykernel

Write-Host "==> Registering Jupyter kernel 'Python (Transfer Learning)'"
python -m ipykernel install --user --name transfer-learning --display-name "Python (Transfer Learning)"

Write-Host "==> Smoke test"
python -c "import transfer_learning as tl; tl.hello()"

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Next:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python scripts\prefetch_data.py    # download datasets before class"
Write-Host "  jupyter lab                        # open notebooks\01_why_transfer_learning.ipynb"
