"""OCR страниц без текстового слоя, затем переиндексация руководств.

Запуск:
    ./.venv/bin/python -m scripts.ocr_pages
    ./.venv/bin/python -m scripts.ocr_pages --manual yamz536-re --limit 5
    ./.venv/bin/python -m scripts.ocr_pages --force --no-reindex
"""
from __future__ import annotations

import argparse

from app.core.config import settings
from app.ocr import pages as ocr_pages
from app.rag import page_images
from app.storage import db


def _manuals(only: str = "") -> list[tuple[str, str]]:
    items = []
    for row in db.rows("SELECT id, title FROM manuals ORDER BY id"):
        if page_images.pdf_path(row["id"]):
            items.append((row["id"], row.get("title") or row["id"]))
    if only:
        items = [item for item in items if item[0] == only]
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="OCR страниц PDF без текста")
    parser.add_argument("--manual", default="", help="только один source_id")
    parser.add_argument("--limit", type=int, default=0, help="страниц на источник")
    parser.add_argument("--force", action="store_true", help="пересчитать кэш")
    parser.add_argument("--no-reindex", action="store_true",
                        help="не пересобирать manuals.jsonl после OCR")
    args = parser.parse_args()

    if not ocr_pages.available():
        print("OCR недоступен: задайте OCR_PROVIDER=ollama и OCR_MODEL")
        return 1
    sources = _manuals(args.manual)
    if not sources:
        print("нет руководств с локальным PDF")
        return 1
    settings.ensure_dirs()
    total = {"recognized": 0, "empty": 0, "failed": 0}
    for source_id, title in sources:
        result = ocr_pages.ocr_source(source_id, force=args.force, limit=args.limit)
        for key in total:
            total[key] += result[key]
        print(f"{source_id} · {title}: страниц {result['pages']}, "
              f"распознано {result['recognized']}, пусто {result['empty']}, "
              f"ошибок {result['failed']}")
    if not args.no_reindex and total["recognized"]:
        from scripts import ingest_manuals
        ingest_manuals.main()
    print(f"итого: распознано {total['recognized']}, пусто {total['empty']}, "
          f"ошибок {total['failed']}")
    return 0 if not total["failed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
