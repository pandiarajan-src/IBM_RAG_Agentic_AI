#!/usr/bin/env bash
# =============================================================================
# setup_mac.sh -- one-time machine setup for this lab (macOS)
#
# This is the macOS version of what Linux tutorials do with `apt install`.
# On a Mac the equivalent package manager is Homebrew (`brew`).
#
#   Linux:  sudo apt install postgresql        Mac:  brew install postgresql@17
#
# What this script does:
#   1. installs + starts Postgres (the database)           [Homebrew]
#   2. picks the newest Python you ALREADY have in pyenv    [pyenv]
#   3. creates the virtual environment + installs libraries [uv]
#
# Run it from the lab folder:   ./scripts/setup_mac.sh
# =============================================================================
set -euo pipefail                      # stop at the first error; unset variables are errors
cd "$(dirname "$0")/.."                # work from the lab folder, wherever we were started

# Which Postgres to install.  Change it if you prefer another version:
#   PG_FORMULA=postgresql@18 ./scripts/setup_mac.sh
PG_FORMULA="${PG_FORMULA:-postgresql@17}"

# ---- 1. Postgres -------------------------------------------------------------
if ! command -v brew >/dev/null; then
  echo "Homebrew is required. Install it from https://brew.sh and re-run." >&2
  exit 1
fi

if ! brew list "$PG_FORMULA" >/dev/null 2>&1; then
  echo ">> Installing $PG_FORMULA ..."
  brew install "$PG_FORMULA"
else
  echo ">> $PG_FORMULA already installed."
fi

echo ">> Starting Postgres in the background (it restarts automatically at login) ..."
brew services start "$PG_FORMULA" >/dev/null || true

# Homebrew does not put Postgres commands (psql, createdb ...) on your PATH.
PG_BIN="$(brew --prefix "$PG_FORMULA")/bin"
echo ">> Waiting for Postgres to accept connections ..."
for _ in $(seq 1 30); do
  "$PG_BIN/pg_isready" -q && break
  sleep 1
done
"$PG_BIN/pg_isready"

# ---- 2. Python: newest version ALREADY installed in pyenv --------------------
# We deliberately do NOT install a new Python; we reuse the newest one you have.
PYTHON_ARG=()
if command -v pyenv >/dev/null; then
  # `pyenv versions --bare` lists installed versions, e.g. 3.12.4 / 3.13.1.
  # grep keeps real releases (3.13.1), dropping "system" and names like 3.14-dev.
  # sort -V sorts version numbers properly (3.9 < 3.10 < 3.13) and tail picks the newest.
  LATEST="$(pyenv versions --bare | grep -E '^[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1 || true)"
  if [ -n "$LATEST" ]; then
    echo ">> Newest pyenv Python found: $LATEST"
    PYTHON_BIN="$(PYENV_VERSION="$LATEST" pyenv which python)"
    PYTHON_ARG=(--python "$PYTHON_BIN")
    echo "$LATEST" > .python-version     # remember the choice for uv
  fi
fi
[ ${#PYTHON_ARG[@]} -eq 0 ] && echo ">> pyenv Python not found; letting uv choose a Python."

# ---- 3. uv: virtual environment + dependencies ------------------------------
command -v uv >/dev/null || { echo "uv is required: brew install uv" >&2; exit 1; }
echo ">> Creating .venv and installing libraries with uv ..."
# (the ${arr[@]+...} form keeps macOS's old bash 3.2 happy when the array is empty)
uv venv ${PYTHON_ARG[@]+"${PYTHON_ARG[@]}"} --allow-existing
uv sync

echo
echo "Setup complete. Next step:  ./scripts/load_chinook.sh"
