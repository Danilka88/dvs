"""Локальный разбор фото через Ollama vision."""
from __future__ import annotations

import base64

import httpx

from app.core.config import settings

PROMPT = (
    "Ты помогаешь автомеханику. Опиши, что изображено: деталь, узел или повреждение. "
    "Коротко: 2–3 предложения, только то, что видно. Если это не деталь машины, скажи прямо."
)


def describe(image_bytes: bytes) -> str | None:
    # demo — только фикстуры: в демо-режиме никаких сетевых вызовов
    if settings.mode in ("hosted", "demo") or settings.vision_provider != "ollama":
        return None
    payload = {
        "model": settings.vision_model,
        "prompt": PROMPT,
        "images": [base64.b64encode(image_bytes).decode("ascii")],
        "stream": False,
    }
    try:
        with httpx.Client(timeout=120.0) as client:
            r = client.post(f"{settings.ollama_base_url}/api/generate", json=payload)
        if r.status_code != 200:
            return None
        return (r.json().get("response") or "").strip() or None
    except Exception:
        return None
