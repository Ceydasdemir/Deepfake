#!/usr/bin/env bash
# Installs what is missing and opens the web interface. Usage: bash web_ui/start.sh [--demo]
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .venv/ready ]; then
  PY=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
      PY=$c; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ and run this again."
    exit 1
  fi
  echo "Installing the required packages. This takes a few minutes and is done only once."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install -q -r requirements.txt
  .venv/bin/python -m pip install -q --no-deps facenet-pytorch==2.6.0
  touch .venv/ready
fi

if [ "${1:-}" = "--demo" ]; then
  export DEEPFAKE_UI_DEMO=1
else
  if [ -z "${DFB_REPO:-}" ] && [ ! -f models/DeepfakeBench/training/networks/xception.py ]; then
    echo "Downloading the DeepfakeBench source code."
    mkdir -p models/DeepfakeBench
    curl -fsSL https://github.com/SCLBD/DeepfakeBench/archive/f188b1c105465e2e5377eb536a95022ae0e4522d.tar.gz \
      | tar -xz -C models/DeepfakeBench --strip-components 1
  fi
  if [ -z "${DETECTOR_CHECKPOINT:-}" ] && [ ! -f models/xception_best.pth ] \
     && [ -f "$HOME/Downloads/xception_best.pth" ]; then
    export DETECTOR_CHECKPOINT="$HOME/Downloads/xception_best.pth"
  fi
fi
exec .venv/bin/python -m streamlit run app.py
