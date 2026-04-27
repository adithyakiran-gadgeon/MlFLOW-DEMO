#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Prefer the project's venv if it has mlflow installed; otherwise fall back.
VENV_PY="python3"
VENV_BIN=""
if [[ -x ".venv/bin/python" ]]; then
  if .venv/bin/python -c "import mlflow" >/dev/null 2>&1; then
    VENV_PY=".venv/bin/python"
    VENV_BIN=".venv/bin"
  fi
fi

# Keep data local to this project (default file store under ./mlruns).
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-}"

"$VENV_PY" -c "import mlflow; print('MLflow version:', mlflow.__version__)"

if [[ -n "$VENV_BIN" ]]; then
  "$VENV_BIN/mlflow" ui --host 127.0.0.1 --port 5000
else
  python3 -m mlflow ui --host 127.0.0.1 --port 5000
fi

