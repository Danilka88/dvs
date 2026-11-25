"""Матрица возможностей: что реально работает в текущем окружении и почему."""
from __future__ import annotations

import time

import httpx

from app.core.config import settings

_cache: dict = {"at": 0.0, "ollama": None, "models": []}


def _ollama_state() -> tuple[bool, list[str]]:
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
    caps.append(item("bm25", "Поиск по руководствам", "on", "", "точные обозначения и номера страниц"))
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
    ocr_status = "precomputed"
    if not demo and not hosted and ollama_ok and settings.ocr_provider == "ollama" and _has(settings.ocr_model, names):
        ocr_status = "on"
    caps.append(item(
        "ocr", "Распознавание сканов", ocr_status,
        "" if ocr_status == "on" else ("на стенде OCR выполнен заранее" if hosted else "модель OCR недоступна"),
        "" if ocr_status == "on" else "новые сканы обрабатываются только на локальной машине",
    ))
    vis_status = "precomputed"
    if not demo and not hosted and ollama_ok and settings.vision_provider == "ollama" and _has(settings.vision_model, names):
        vis_status = "on"
    caps.append(item(
        "vision", "Разбор фото детали", vis_status,
        "" if vis_status == "on" else ("на стенде vision-модель недоступна" if hosted else "нет vision-модели"),
        "" if vis_status == "on" else "фото принимается, ответ из подготовленного примера",
    ))
    caps.append(item("translate", "Перевод руководств", "precomputed", "перевод выполнен заранее",
                     "переключатель оригинала работает, новый перевод — нет"))
    caps.append(item("voice", "Голосовой ввод", "on", "", "браузерное распознавание или записанный транскрипт"))
    return {
        "mode": settings.mode,
        "llm_model": settings.llm_model if settings.llm_enabled else None,
        "ollama": ollama_ok,
        "items": caps,
    }
