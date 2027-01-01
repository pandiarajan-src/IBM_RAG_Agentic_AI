#!/usr/bin/env bash
# One-time setup for Lab 13 on a Mac.   Run:  bash setup_mac.sh
# It never installs Python for you and never uses pip.
set -euo pipefail
cd "$(dirname "$0")"

# The original course ran on Linux and used `apt`. On a Mac we use Homebrew (`brew`).
need() { command -v "$1" >/dev/null || { echo "$1 not found. Install it with:  $2"; exit 1; }; }
need brew   'see https://brew.sh'
need pyenv  'brew install pyenv'
need uv     'brew install uv'
need ollama 'brew install --cask ollama-app   (then open the Ollama app once)'

echo "== 1/4 Python (pyenv) =="
# Newest Python that is ALREADY installed. `sort -V` sorts version numbers correctly.
PY_VERSION=$(pyenv versions --bare | grep -E '^3\.[0-9]+\.[0-9]+$' | sort -V | tail -1 || true)
case "$PY_VERSION" in
  3.12.*|3.13.*|3.14.*) echo "Using Python $PY_VERSION" ;;
  "") echo "pyenv has no Python installed. See: pyenv versions"; exit 1 ;;
  *)  echo "Newest pyenv Python is $PY_VERSION. This lab was tested up to 3.14 and needs 3.12+."
      echo "Choose one yourself:  pyenv local <version>  then  uv sync"; exit 1 ;;
esac
pyenv local "$PY_VERSION"

echo "== 2/4 Ollama models =="
ollama list >/dev/null 2>&1 || { echo "Ollama is not running. Open the Ollama app and re-run."; exit 1; }
ollama pull gemma3:4b
ollama pull nomic-embed-text

echo "== 3/4 Libraries (uv) =="
uv sync --python "$(PYENV_VERSION=$PY_VERSION pyenv which python)"

echo "== 4/4 Offline tests =="
uv run pytest -q --ignore=tests/test_live.py

echo
echo "Done. Next:  uv run python app.py    then open http://127.0.0.1:7860"
