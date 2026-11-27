#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "Нужен Python 3.10 или новее" >&2
    exit 1
  fi
  python3 -m venv .venv
  ./.venv/bin/pip install -q -r requirements.txt
fi
# схема БД создаётся пустой: синтетический демо-корпус больше не нужен
if [ ! -f data/app.db ]; then
  ./.venv/bin/python -c "from app.storage import db; db.init()"
fi
# контур v6: 50 ТС и 195 проверок. Индекс manuals.jsonl в репозиторий не входит;
# если его нет, пробуем собрать из руководств (путь задаётся MANUALS_DIR).
# пустой файл — тоже неготовый индекс: иначе предупреждение не покажется и поиск молча пуст
if [ ! -s data/knowledge/manuals.jsonl ]; then
  ./.venv/bin/python -m scripts.ingest_manuals || true
fi
if [ ! -s data/knowledge/manuals.jsonl ]; then
  echo "ВНИМАНИЕ: индекс руководств пуст (нет PDF в materials или индексация не удалась) — поиск по руководствам будет пустым" >&2
fi
if ! ./.venv/bin/python -c "import sqlite3,sys; c=sqlite3.connect('data/app.db'); sys.exit(0 if c.execute('select count(*) from sessions').fetchone()[0] >= 195 else 1)" 2>/dev/null; then
  ./.venv/bin/python -m scripts.import_v6
fi
exec ./.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
