"""Оригиналы страниц PDF: локальный рендер в WebP и кэш.

Документы руководств не попадают в git и не публикуются. Здесь только
превращаем страницу PDF в картинку, чтобы схемы и таблицы-изображения были
доступны человеку. Кэш лежит в data/cache/pages (игнорируется git).
"""
from __future__ import annotations

import logging
import pathlib
import re
import shutil
import threading
import time

import pypdfium2 as pdfium

from app.core.config import settings
from app.storage import db

# pypdfium2 — PDFium, лицензия BSD/Apache-совместимая. Рендерим локально,
# без внешних сервисов и без отправки страниц куда-либо.
FULL_SCALE = 3.0          # ~216 DPI: схемы и мелкий текст остаются читаемыми
THUMB_SCALE = 0.4         # ~29 DPI: превью для списка страниц
FULL_QUALITY = 82
THUMB_QUALITY = 75
VARIANTS = ("full", "thumb")

logger = logging.getLogger(__name__)

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_render_guard = threading.Lock()   # PDFium не любит параллельные вызовы
_count_cache: dict[str, tuple[float, int]] = {}

# Соответствие id → файл нужно и тогда, когда таблица manuals ещё не заполнена
# (например, в тестах индекс подложен напрямую). Список совпадает с ingest_manuals.
MANUAL_FILES = {
    "yamz236-re": "ЯМЗ_236_руководство по эксплуатации.pdf",
    "yamz236-rk": "ЯМЗ_236_руководство по РЕМОНТУ.pdf",
    "yamz536-re": "yamz-536_re_2016.pdf",
    "yamz536-rk": "yamz-536_rk_2013.pdf",
    "zmz5234-rk": "zmz-5234_rk_2025.pdf",
    "zmz409-rk": "zmz-40904-40905_rk_2025.pdf",
}


def _manuals_base() -> pathlib.Path:
    configured = settings.manuals_dir.strip() if getattr(settings, "manuals_dir", "") else ""
    return pathlib.Path(configured) if configured else \
        settings.root.parent / "materials" / "007_хакатон_ИИ"


def _safe_name(source_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", source_id or "source")[:120]


def _canonical_manual_id(source_id: str) -> str:
    if db.one("SELECT id FROM manuals WHERE id=?", (source_id,)):
        return source_id
    try:
        from app.rag.manuals import index
    except Exception:
        return source_id
    for chunk in index.chunks:
        if chunk.get("manual_id") == source_id:
            return source_id
        if chunk.get("manual") == source_id:
            return chunk.get("manual_id", source_id)
    return source_id


def _manual_pdf(source_id: str) -> pathlib.Path | None:
    canonical = _canonical_manual_id(source_id)
    row = db.one("SELECT file FROM manuals WHERE id=?", (canonical,))
    file_name = (row or {}).get("file") or MANUAL_FILES.get(canonical)
    if not file_name:
        return None
    path = _manuals_base() / file_name
    return path if path.is_file() else None


def _vehicle_doc_pdf(source_id: str) -> pathlib.Path | None:
    row = db.one("SELECT * FROM documents WHERE source_id=?", (source_id,))
    if not row:
        return None
    folder = settings.knowledge_dir / "sources" / (row.get("vehicle_id") or "")
    if not folder.is_dir():
        return None
    for candidate in folder.glob(f"{row.get('id', '')}.*"):
        if candidate.suffix.lower() == ".pdf" and candidate.is_file():
            return candidate
    return None


def pdf_path(source_id: str) -> pathlib.Path | None:
    """Разрешённый путь к PDF. Только известные источники, без путей из запроса."""
    if not source_id:
        return None
    return _vehicle_doc_pdf(source_id) or _manual_pdf(source_id)


def _pdf_page_count(path: pathlib.Path) -> int:
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return 0
    cached = _count_cache.get(str(path))
    if cached and cached[0] == stamp:
        return cached[1]
    try:
        with _render_guard:
            doc = pdfium.PdfDocument(str(path))
            try:
                count = len(doc)
            finally:
                doc.close()
    except Exception:
        count = 0
    _count_cache[str(path)] = (stamp, count)
    return count


def page_count(source_id: str) -> int:
    path = pdf_path(source_id)
    if path:
        return _pdf_page_count(path)
    row = db.one("SELECT pages FROM manuals WHERE id=?", (source_id,))
    if row and row.get("pages"):
        return int(row["pages"])
    row = db.one("SELECT pages FROM documents WHERE source_id=?", (source_id,))
    if row and row.get("pages"):
        return int(row["pages"])
    return 0


def _cache_path(source_id: str, page: int, variant: str) -> pathlib.Path:
    return settings.cache_dir / "pages" / _safe_name(source_id) / f"{page:04d}-{variant}.webp"


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.Lock()
        return lock


def render_page(source_id: str, page: int, variant: str = "full",
                force: bool = False) -> pathlib.Path | None:
    """Отрендерить страницу в WebP и вернуть путь к кэшу.

    Возвращает None, если источник/страница неизвестны или PDF недоступен.
    """
    if variant not in VARIANTS:
        return None
    path = pdf_path(source_id)
    if not path:
        return None
    total = page_count(source_id)
    if total and not (1 <= page <= total):
        return None
    target = _cache_path(source_id, page, variant)
    if not force and target.is_file():
        try:
            if target.stat().st_mtime >= path.stat().st_mtime:
                return target
        except OSError as exc:
            logger.debug("не удалось сравнить кэш страницы: %s", exc)

    with _lock_for(f"{source_id}:{page}:{variant}"):
        if not force and target.is_file():
            try:
                if target.stat().st_mtime >= path.stat().st_mtime:
                    return target
            except OSError as exc:
                logger.debug("не удалось сравнить кэш страницы: %s", exc)
        target.parent.mkdir(parents=True, exist_ok=True)
        with _render_guard:
            doc = None
            try:
                doc = pdfium.PdfDocument(str(path))
                if not (1 <= page <= len(doc)):
                    return None
                pdf_page = doc[page - 1]
                bitmap = pdf_page.render(scale=FULL_SCALE if variant == "full" else THUMB_SCALE)
                image = bitmap.to_pil()
                if image.mode != "RGB":
                    image = image.convert("RGB")
                tmp = target.with_name(f".{target.stem}-{int(time.time() * 1000)}.tmp")
                image.save(tmp, format="WEBP",
                           quality=FULL_QUALITY if variant == "full" else THUMB_QUALITY,
                           method=4)
                tmp.replace(target)
                return target
            except Exception as exc:  # битый PDF не должен ронять API
                logger.warning("не удалось отрендерить %s стр. %s (%s): %s",
                               source_id, page, variant, exc)
                return None
            finally:
                if doc is not None:
                    try:
                        doc.close()
                    except Exception as exc:  # закрытие не влияет на ответ
                        logger.debug("не удалось закрыть PDF %s: %s", source_id, exc)


def image_url(source_id: str, page: int, variant: str = "full") -> str:
    from urllib.parse import quote

    return (f"/api/sources/{quote(source_id, safe='')}/pages/{page}/image"
            f"?variant={variant}")


def invalidate(source_id: str) -> None:
    """Удалить кэш страниц источника (например, при удалении документа машины)."""
    folder = settings.cache_dir / "pages" / _safe_name(source_id)
    shutil.rmtree(folder, ignore_errors=True)
