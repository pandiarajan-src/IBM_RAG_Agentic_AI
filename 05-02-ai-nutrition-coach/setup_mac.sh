#!/usr/bin/env bash
# setup_mac.sh - one-time setup for Lab 11 on a Mac.   Run:  bash setup_mac.sh
#
# It does four things, and explains each one as it goes:
#   1. asks pyenv which Python versions you ALREADY have and picks the newest 3.14.x (or above)
#   2. makes sure Ollama exists and pulls the two models (gemma3:4b, nomic-embed-text)
#   3. runs `uv sync` to build .venv with the latest libraries
#   4. runs the offline tests as a health check
# It never installs Python for you and never uses pip.
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/4 Python (pyenv) =="
command -v pyenv >/dev/null || { echo "pyenv not found. Install it: brew install pyenv"; exit 1; }
# `pyenv versions --bare` lists installed versions, one per line. We keep 3.14+ (3.14.x, 3.15.x...)
# and `sort -V` sorts version numbers properly (3.14.10 comes AFTER 3.14.9). tail -1 = the newest.
PY_VERSION=$(pyenv versions --bare | grep -E '^3\.(1[4-9]|[2-9][0-9])\.[0-9]+$' | sort -V | tail -1 || true)
if [ -z "$PY_VERSION" ]; then
  echo "No Python 3.14+ in pyenv. See which versions you have with:  pyenv versions"
  echo "Install one (your choice) with:  pyenv install 3.14   then run this script again."
  exit 1
fi
echo "Using Python $PY_VERSION"
pyenv local "$PY_VERSION"                       # writes a .python-version file in this folder
PY_BIN="$(PYENV_VERSION=$PY_VERSION pyenv which python)"

echo "== 2/4 Ollama and models =="
command -v ollama >/dev/null || { echo "Ollama not found. Install it: brew install --cask ollama   (then open the app once)"; exit 1; }
ollama list >/dev/null 2>&1 || { echo "Ollama is not running. Open the Ollama app (or run: ollama serve) and re-run this script."; exit 1; }
ollama pull gemma3:4b             # the vision + chat model   (~3.3 GB, skipped quickly if you have it)
ollama pull nomic-embed-text      # the embedding model       (~270 MB)

echo "== 3/4 Libraries (uv) =="
command -v uv >/dev/null || { echo "uv not found. Install it: brew install uv"; exit 1; }
uv sync --python "$PY_BIN"         # reads pyproject.toml, builds .venv with the newest libraries

echo "== 4/4 Health check (offline tests, no AI needed) =="
uv run pytest -q

echo
echo "All set.  Next:"
echo "  uv run python step1_see_food.py data/photos/<your photo>.jpg"
echo "  uv run uvicorn app:app --reload      # then open http://127.0.0.1:8000"
