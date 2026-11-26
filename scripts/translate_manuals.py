"""Локальный перевод фрагментов CN/EN-руководств с проверкой чисел.

Запуск:
    ./.venv/bin/python -m scripts.translate_manuals --manual cummins-zh
    ./.venv/bin/python -m scripts.translate_manuals --limit 20 --force
"""
from __future__ import annotations

import argparse

from app.rag import translation
from app.rag.manuals import index


def main() -> int:
    parser = argparse.ArgumentParser(description="Перевод фрагментов руководств")
    parser.add_argument("--manual", default="", help="только один manual_id")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    chunks = [chunk for chunk in index.chunks if not chunk.get("vehicle_id")]
    if args.manual:
        chunks = [chunk for chunk in chunks if chunk.get("manual_id") == args.manual]
    if not chunks:
        print("нет фрагментов для перевода")
        return 1
    result = translation.translate_chunks(chunks, force=args.force, limit=args.limit)
    index.reload()
    print(f"кандидатов {result['chunks']}, переведено {result['translated']}, "
          f"ошибок {result['failed']}")
    return 0 if not result["failed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
