#!/usr/bin/env bash
# Transfer Learning — one-shot environment setup (macOS / Linux)
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"

echo "==> Using $($PY -V) at $(command -v $PY)"

# torchvision needs the lzma module; some pyenv builds lack it.
if ! $PY -c "import lzma" 2>/dev/null; then
  echo "!! This Python was built without the '_lzma' module, which torchvision needs."
  echo "   Fix: brew install xz && pyenv install --force \$($PY -V | cut -d' ' -f2)"
  echo "   Or:  PYTHON=/opt/homebrew/bin/python3 bash scripts/setup.sh"
  exit 1
fi

echo "==> Creating virtual environment in .venv"
$PY -m venv .venv
source .venv/bin/activate

echo "==> Installing dependencies (torch is ~2 GB, this takes a few minutes)"
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install jupyterlab ipykernel

echo "==> Registering Jupyter kernel 'Python (Transfer Learning)'"
python -m ipykernel install --user --name transfer-learning --display-name "Python (Transfer Learning)"

echo "==> Smoke test"
python -c "import transfer_learning as tl; tl.hello()"

cat <<'MSG'

✅ Setup complete.

Next:
  source .venv/bin/activate
  python scripts/prefetch_data.py     # download datasets before class
  jupyter lab                         # open notebooks/01_why_transfer_learning.ipynb
MSG
