"""Локальный перевод фрагментов руководств с проверкой чисел.

Перевод не заменяет оригинал: он лежит отдельным слоем и привязывается к
chunk_id. Числа и единицы сверяются до и после перевода.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections import Counter

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_PATH = settings.cache_dir / "translations.jsonl"

_NUM = re.compile(
    r"\d+(?:[.,]\d+)?(?:\s*[…–—-]\s*\d+(?:[.,]\d+)?)?\s*"
    r"(?:мм/с|кПа|МПа|бар|кгс/см2|Н·м|Нм|км|мм|°C|%|об/мин|мин|с)(?![а-яёa-z])",
    re.I,
)


def _hash(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8"), usedforsecurity=False).hexdigest()


def _norm(value: str) -> str:
    value = re.sub(r"\s+", "", value or "").replace(",", ".")
    return re.sub(r"\.{2,}|…|[–—-]", "…", value).lower()


def numbers_ok(source: str, translated: str) -> bool:
    """Мультимножество чисел с единицами должно сохраниться."""
    return Counter(_norm(v) for v in _NUM.findall(source or "")) == \
        Counter(_norm(v) for v in _NUM.findall(translated or ""))


def load() -> dict[str, dict]:
    result: dict[str, dict] = {}
    if not _PATH.exists():
        return result
    for line in _PATH.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
            if item.get("chunk_id") and item.get("text"):
                result[item["chunk_id"]] = item
        except (ValueError, KeyError):
            continue
    return result


def _save(records: dict[str, dict]) -> None:
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _PATH.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(item, ensure_ascii=False)
                             for item in records.values()) + ("\n" if records else ""),
                   encoding="utf-8")
    tmp.replace(_PATH)


def _translate(text: str, lang: str) -> str:
    prompt = (
        f"Переведи фрагмент руководства с языка {lang} на русский. "
        "Сохрани все числа, единицы измерения, латинские обозначения, артикулы "
        "и ссылки на рисунки без изменений. Не добавляй пояснений. "
        "Верни только перевод.\n\n" + text
    )
    payload = {
        "model": settings.translate_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }
    with httpx.Client(timeout=180.0) as client:
        response = client.post(f"{settings.ollama_base_url}/api/generate", json=payload)
    response.raise_for_status()
    value = (response.json().get("response") or "").strip()
    return re.sub(r"^```(?:[a-z]+)?|```$", "", value, flags=re.MULTILINE).strip()


def translate_chunk(chunk: dict, force: bool = False) -> dict | None:
    chunk_id = str(chunk.get("chunk_id") or "")
    source = (chunk.get("text") or "").strip()
    lang = (chunk.get("lang") or "").upper()
    if not chunk_id or not source or lang in ("", "RU"):
        return None
    records = load()
    current = records.get(chunk_id)
    digest = _hash(source)
    if current and not force and current.get("source_hash") == digest:
        return current
    try:
        translated = _translate(source, lang)
    except Exception as exc:  # перевод не должен ронять индексацию
        logger.warning("перевод %s не удался: %s", chunk_id, exc)
        return None
    if not translated:
        return None
    record = {
        "chunk_id": chunk_id,
        "lang": lang,
        "text": translated,
        "model": settings.translate_model,
        "source_hash": digest,
        "numbers_ok": numbers_ok(source, translated),
    }
    with _lock:
        records = load()
        records[chunk_id] = record
        _save(records)
    return record


def translate_chunks(chunks: list[dict], force: bool = False, limit: int = 0) -> dict:
    done = skipped = failed = 0
    candidates = [c for c in chunks
                  if (c.get("lang") or "").upper() not in ("", "RU")]
    if limit:
        candidates = candidates[:limit]
    for chunk in candidates:
        record = translate_chunk(chunk, force=force)
        if record:
            done += 1
        else:
            failed += 1
    return {"chunks": len(candidates), "translated": done, "skipped": skipped,
            "failed": failed}


def attach(chunks: list[dict]) -> None:
    """Добавить переводы к чанкам, не меняя оригинальный text."""
    records = load()
    for chunk in chunks:
        record = records.get(chunk.get("chunk_id"))
        if not record:
            continue
        chunk["text_translated"] = record.get("text", "")
        chunk["translation_lang"] = record.get("lang", "")
        chunk["translation_numbers_ok"] = bool(record.get("numbers_ok"))
        chunk["translated"] = True
