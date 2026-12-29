#!/usr/bin/env bash
# Builds ManKas on macOS or Linux (needs Python 3.10 - 3.12).
#   ./build.sh          every algorithm (on a Mac PyTorch includes Apple MPS; on Linux it is the CPU build)
#   ./build.sh lite     smallest app: the large libraries are left out
#   ./build.sh gpu URL  Linux with NVIDIA or AMD ROCm; URL is the "index-url" shown on pytorch.org
set -euo pipefail
cd "$(dirname "$0")"
KIND="${1:-cpu}"
if [ "$KIND" = gpu ] && [ -z "${2:-}" ]; then echo "Give the index-url from pytorch.org."; exit 1; fi
PY="$(command -v python3.12 || command -v python3)"
"$PY" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info < (3,13) else 1)' || { echo "Install Python 3.12 first."; exit 1; }
"$PY" -m venv ".venv-$KIND"
source ".venv-$KIND/bin/activate"
python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller
pip install pywebview || echo "pywebview not installed - the app will open in your browser."
if [ "$KIND" != lite ]; then
  if [ "$KIND" = gpu ]; then pip install -r requirements-torch.txt --index-url "$2"
  elif [ "$(uname)" = Darwin ]; then pip install -r requirements-torch.txt
  else pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu; fi
  pip install -r requirements-algorithms.txt
fi
python tests/test_engine.py
if [ "$KIND" = lite ]; then python tools/build.py --lite; else python tools/build.py; fi
