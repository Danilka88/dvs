"""Прогрев кэша оригиналов страниц PDF.

Запуск:
    ./.venv/bin/python -m scripts.render_pages
    ./.venv/bin/python -m scripts.render_pages --manual yamz536-re --thumbs
    ./.venv/bin/python -m scripts.render_pages --force

Картинки лежат в data/cache/pages и не попадают в git. Исходные PDF не
копируются: читаем только известные источники (руководства и документы машин).
"""
from __future__ import annotations

import argparse
import time

from app.core.config import settings
from app.rag import page_images
from app.storage import db


def _sources(only: str = "") -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for row in db.rows("SELECT id, title FROM manuals ORDER BY id"):
        if page_images.pdf_path(row["id"]):
            items.append((row["id"], row.get("title") or row["id"]))
    for row in db.rows("SELECT source_id, title FROM documents ORDER BY title"):
        if page_images.pdf_path(row["source_id"]):
            items.append((row["source_id"], row.get("title") or row["source_id"]))
    if only:
        items = [item for item in items if item[0] == only]
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Рендер страниц PDF в локальный кэш")
    parser.add_argument("--manual", default="", help="только один source_id")
    parser.add_argument("--thumbs", action="store_true", help="делать и превью")
    parser.add_argument("--force", action="store_true", help="перерендерить заново")
    parser.add_argument("--limit", type=int, default=0, help="ограничить число страниц")
    args = parser.parse_args()

    settings.ensure_dirs()
    sources = _sources(args.manual)
    if not sources:
        print("нет доступных PDF: проверьте MANUALS_DIR или загруженные документы")
        return 1

    variants = ("full", "thumb") if args.thumbs else ("full",)
    started = time.monotonic()
    rendered = failed = 0
    pages_done = 0
    total_pages = 0
    for source_id, title in sources:
        total = page_images.page_count(source_id)
        total_pages += total
        print(f"\n{source_id} · {title} · {total} стр.")
        for number in range(1, total + 1):
            if args.limit and pages_done >= args.limit:
                break
            pages_done += 1
            for variant in variants:
                path = page_images.render_page(source_id, number, variant, force=args.force)
                if path:
                    rendered += 1
                else:
                    failed += 1
            if number % 50 == 0:
                print(f"  {number}/{total}")
        if args.limit and pages_done >= args.limit:
            break

    size = sum(p.stat().st_size for p in (settings.cache_dir / "pages").rglob("*.webp"))
    elapsed = time.monotonic() - started
    print(f"\nготово: {rendered} файлов, ошибок {failed}, "
          f"страниц в источниках {total_pages}, кэш {size / 1024 / 1024:.1f} МБ, "
          f"{elapsed:.1f} с")
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
