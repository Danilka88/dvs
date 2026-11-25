#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  ./.venv/bin/pip install -q -r requirements.txt
fi
# база и индекс наполняются вместе: индекс мог не сохраниться при чистой установке
if [ ! -f data/app.db ] || [ ! -f data/knowledge/index.jsonl ]; then
  ./.venv/bin/python -m scripts.seed
fi
exec ./.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
