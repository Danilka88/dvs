"""OCR страниц PDF: deepseek-ocr через локальный Ollama, с дисковым кэшем.

Сканы не покидают машину. Кэш лежит в data/cache/ocr и не коммитится.
"""
from __future__ import annotations

import base64
import json
import logging
import pathlib
import re
import threading
import time

import httpx

from app.core.config import settings
from app.rag import page_images

logger = logging.getLogger(__name__)
_lock = threading.Lock()
PROMPT = "<image>\nFree OCR."
FALLBACK_PROMPT = "OCR this page."
_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]{2,}")


def usable_text(text: str) -> bool:
    """Отсечь мусор OCR: чертежи с повторяющимися буквами и пустые таблицы."""
    value = (text or "").strip()
    if len(value) < 40:
        return False
    if value.count("|Col") >= 20:
        return False
    words = _WORD.findall(value)
    if len(words) < 5:
        return False
    unique = len({word.lower() for word in words}) / len(words)
    return unique >= 0.30


def _safe_name(source_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", source_id or "source")[:120]


def _cache_path(source_id: str, page: int) -> pathlib.Path:
    return settings.cache_dir / "ocr" / _safe_name(source_id) / f"{page:04d}.json"


def available() -> bool:
    """Провайдер настроен. Наличие модели проверяет /api/capabilities."""
    return settings.ocr_provider == "ollama" and bool(settings.ocr_model)


def _pdf_mtime(source_id: str) -> float:
    path = page_images.pdf_path(source_id)
    try:
        return path.stat().st_mtime if path else 0.0
    except OSError:
        return 0.0


def read_cache(source_id: str, page: int) -> str | None:
    path = _cache_path(source_id, page)
    try:
        item = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if float(item.get("mtime") or 0) != _pdf_mtime(source_id):
        return None
    text = str(item.get("text") or "").strip()
    if item.get("usable") is False:
        return ""
    return text if usable_text(text) else ""


def _save_cache(source_id: str, page: int, text: str, usable: bool) -> None:
    path = _cache_path(source_id, page)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "text": text, "usable": usable, "model": settings.ocr_model,
        "mtime": _pdf_mtime(source_id), "at": int(time.time()),
    }, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _run_ocr(image: pathlib.Path, prompt: str) -> str:
    payload = {
        "model": settings.ocr_model,
        "prompt": prompt,
        "images": [base64.b64encode(image.read_bytes()).decode("ascii")],
        "stream": False,
        "options": {"temperature": 0},
    }
    with httpx.Client(timeout=180.0) as client:
        response = client.post(f"{settings.ollama_base_url}/api/generate", json=payload)
    response.raise_for_status()
    return (response.json().get("response") or "").strip()


def _recognize(image: pathlib.Path) -> str:
    text = _run_ocr(image, PROMPT)
    if not usable_text(text):
        # для таблиц и страниц с подписями Free OCR иногда возвращает пусто
        fallback = _run_ocr(image, FALLBACK_PROMPT)
        if len(fallback) > len(text):
            text = fallback
    return text


def ocr_page(source_id: str, page: int, force: bool = False) -> str | None:
    """Распознать страницу. Пустая строка — текст не найден/непригоден."""
    if not available():
        return None
    if not force:
        cached = read_cache(source_id, page)
        if cached is not None:
            return cached
    image = page_images.render_page(source_id, page, "full")
    if not image:
        return None
    with _lock:
        try:
            text = _recognize(image)
        except Exception as exc:  # OCR не должен ронять индексацию
            logger.warning("OCR %s стр. %s не удался: %s", source_id, page, exc)
            return None
    ok = usable_text(text)
    _save_cache(source_id, page, text, ok)
    return text if ok else ""


def cached_pages(source_id: str) -> dict[int, str]:
    folder = _cache_path(source_id, 1).parent
    result: dict[int, str] = {}
    if not folder.is_dir():
        return result
    for path in folder.glob("*.json"):
        try:
            page = int(path.stem)
        except ValueError:
            continue
        text = read_cache(source_id, page)
        if text:
            result[page] = text
    return result


def missing_pages(source_id: str) -> list[int]:
    """Страницы без текстового слоя: их и распознаём."""
    from app.rag.manuals import index as manual_index

    total = page_images.page_count(source_id)
    if not total:
        return []
    pages_with_text = {
        int(chunk["pdf_page"]) for chunk in manual_index.chunks
        if chunk.get("manual_id") == source_id and len((chunk.get("text") or "").strip()) >= 40
    }
    return [number for number in range(1, total + 1) if number not in pages_with_text]


def ocr_source(source_id: str, force: bool = False, limit: int = 0) -> dict:
    pages = missing_pages(source_id)
    if limit:
        pages = pages[:limit]
    done = empty = failed = 0
    for number in pages:
        text = ocr_page(source_id, number, force=force)
        if text is None:
            failed += 1
        elif text:
            done += 1
        else:
            empty += 1
    return {"source_id": source_id, "pages": len(pages), "recognized": done,
            "empty": empty, "failed": failed}
