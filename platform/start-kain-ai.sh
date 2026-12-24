#!/bin/sh
# Kain AI - start on macOS or Linux: double-click "Start Kain AI.command" or run ./start-kain-ai.sh
# Needs Python 3.10+ (macOS: python.org installer or `brew install python`).
cd "$(dirname "$0")" || exit 1
PY=$(command -v python3 || command -v python)
if [ -z "$PY" ]; then
  echo "Python is not installed. Install Python 3.10 or newer from https://www.python.org/downloads/"
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "First run: preparing Kain AI, this takes a minute and needs internet once..."
  "$PY" -m venv .venv && .venv/bin/python -m pip install --disable-pip-version-check -q -r requirements-app.txt || {
    echo "Setup failed. Check your internet connection, delete the .venv folder and try again."; exit 1; }
fi
UP_AGENT=1 exec .venv/bin/python run.py --open "$@"
