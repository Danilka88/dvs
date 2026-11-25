#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  ./.venv/bin/pip install -q -r requirements.txt
fi
[ -f data/app.db ] || ./.venv/bin/python -m scripts.seed
exec ./.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
