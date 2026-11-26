"""Матрица возможностей: что реально работает в текущем окружении и почему."""
from __future__ import annotations

import time

import httpx

from app.core.config import settings

_cache: dict = {"at": 0.0, "ollama": None, "models": []}


def _ollama_state() -> tuple[bool, list[str]]:
    # демо работает без сети: локальные модели не опрашиваем
    if settings.mode == "demo":
        return False, []
    now = time.time()
    if _cache["ollama"] is not None and now - _cache["at"] < 30:
        return _cache["ollama"], _cache["models"]
    try:
        with httpx.Client(timeout=1.5) as client:
            r = client.get(f"{settings.ollama_base_url}/api/tags")
            names = [m.get("name", "") for m in r.json().get("models", [])]
        ok = r.status_code == 200
    except Exception:
        ok, names = False, []
    _cache.update(at=now, ollama=ok, models=names)
    return ok, names


def _has(model: str, names: list[str]) -> bool:
    return any(n == model or n.startswith(model.split(":")[0]) for n in names)


def _has_translated_docs() -> bool:
    """Перевод «заранее» — только если такой документ реально есть в базе."""
    try:
        from app.rag import translation
        if translation.load():
            return True
        from app.storage import db
        row = db.one("SELECT COUNT(*) AS n FROM documents WHERE translated=1")
        return bool(row and int(row.get("n") or 0))
    except Exception:
        return False


def capabilities() -> dict:
    demo = settings.mode == "demo"
    hosted = settings.mode == "hosted"
    ollama_ok, names = _ollama_state()

    def item(key: str, title: str, status: str, reason: str = "", consequence: str = "") -> dict:
        return {"key": key, "title": title, "status": status, "reason": reason, "consequence": consequence}

    caps = []
    caps.append(item(
        "llm", "Диагноз и объяснение",
        "on" if (settings.llm_enabled and not demo) else "off",
        "" if settings.llm_enabled and not demo else ("демо-режим" if demo else "не задан LLM_API_KEY"),
        "" if settings.llm_enabled and not demo else "ответы берутся из подготовленных примеров",
    ))
    # живой поиск идёт по manuals.jsonl; index.jsonl старого контура удалён
    index_path = settings.knowledge_dir / "manuals.jsonl"
    try:
        has_index = index_path.exists() and index_path.stat().st_size > 0
    except OSError:
        has_index = False
    caps.append(item(
        "bm25", "Поиск по руководствам",
        "on" if has_index else "off",
        "" if has_index else "индекс не собран — запустите scripts.ingest_manuals",
        "точные обозначения и номера страниц" if has_index else "цитат и страниц не будет",
    ))
    vector_status = "off"
    vector_reason = "нет Ollama на этой машине"
    if demo:
        vector_reason = "демо-режим"
    elif hosted:
        vector_reason = "на стенде нет локальных моделей, поиск на BM25"
    elif ollama_ok and settings.embed_provider == "ollama" and _has(settings.embed_model, names):
        vector_status = "on"
        vector_reason = ""
    caps.append(item(
        "vector", "Векторный поиск", vector_status, vector_reason,
        "хуже на формулировках вроде «стук на холодную»" if vector_status == "off" else "гибрид BM25 + вектор",
    ))
    ocr_status = "off"
    ocr_reason = "OCR не настроен"
    if demo:
        ocr_reason = "демо-режим: OCR не вызывается"
    elif hosted:
        ocr_reason = "на стенде OCR не вызывается"
    elif settings.ocr_provider == "ollama" and ollama_ok and _has(settings.ocr_model, names):
        ocr_status, ocr_reason = "on", ""
    elif settings.ocr_provider == "ollama":
        ocr_reason = "модель OCR не найдена в Ollama"
    caps.append(item(
        "ocr", "Распознавание сканов", ocr_status, ocr_reason,
        "страницы без текста распознаются локально" if ocr_status == "on"
        else "индексируется только текстовый слой PDF и текстовые файлы",
    ))
    vis_status = "off"
    vis_reason = "нет vision-модели"
    if demo:
        vis_reason = "демо-режим: фото не анализируется"
    elif hosted:
        vis_reason = "на стенде vision-модель недоступна"
    elif ollama_ok and settings.vision_provider == "ollama" and _has(settings.vision_model, names):
        vis_status = "on"
        vis_reason = ""
    caps.append(item(
        "vision", "Разбор фото детали", vis_status, vis_reason,
        "" if vis_status == "on" else "фото принимается без разбора — ответ не формируется",
    ))
    translated = _has_translated_docs()
    caps.append(item("translate", "Перевод руководств",
                     "precomputed" if translated else "off",
                     "" if translated else "переведённых документов нет",
                     "переключатель оригинала работает, новый перевод — нет"
                     if translated else "перевод не выполняется"))
    caps.append(item("voice", "Голосовой ввод", "on",
                     "браузерное распознавание речи",
                     "работает в браузерах с SpeechRecognition, иначе кнопка сообщит об ограничении"))
    return {
        "mode": settings.mode,
        "llm_model": settings.llm_model if settings.llm_enabled else None,
        "ollama": ollama_ok,
        "items": caps,
    }
