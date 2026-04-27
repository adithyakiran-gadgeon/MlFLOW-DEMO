#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -x ".venv/bin/python" ]] && .venv/bin/python -c "import streamlit" >/dev/null 2>&1; then
  .venv/bin/streamlit run app.py --server.port 8501 --server.address 0.0.0.0
else
  python3 -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0
fi

