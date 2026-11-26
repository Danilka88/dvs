"""Адаптер моделей: OpenAI-совместимый chat + локальные эмбеддинги."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

import httpx

from app.core import telemetry
from app.core.config import settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def _cache_path(key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return str(settings.cache_dir / f"{digest}.json")


def _headers(session_id: str) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
        "User-Agent": "digital-mechanic/0.1",
    }
    if "opencode.ai" in settings.llm_base_url:
        headers["x-opencode-session"] = session_id
    return headers


def chat(
    messages: list[dict],
    *,
    step: str,
    request_id: str,
    session_id: str = "default",
    tools: list | None = None,
    response_format: dict | None = None,
    max_tokens: int = 800,
    temperature: float = 0.2,
    reasoning_effort: str | None = "none",
    use_cache: bool = True,
    vehicle_id: str = "",
) -> dict[str, Any]:
    if not settings.llm_enabled:
        raise LLMError("LLM не настроена")
    payload: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
    if response_format:
        payload["response_format"] = response_format
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    cache_key = json.dumps(
        {"m": settings.llm_model, "msg": messages, "t": tools, "rf": response_format,
         "mt": max_tokens, "temp": temperature, "re": reasoning_effort},
        ensure_ascii=False, sort_keys=True,
    )
    if use_cache:
        cached_file = _cache_path(cache_key)
        stored: dict = {}
        try:
            with open(cached_file, encoding="utf-8") as fh:
                loaded = json.load(fh)
            stored = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            stored = {}
        data = stored.get("raw") or {}
        if isinstance(data, dict) and data:
            telemetry.log_call(
                request_id=request_id, step=step, model=settings.llm_model,
                provider="cache", usage=data.get("usage", {}), latency_ms=0,
                cached=True, vehicle_id=vehicle_id,
            )
            data["cached"] = True
            data["latency_ms"] = 0
            return data

    last_error: Exception | None = None
    cap = settings.daily_token_cap
    if cap > 0 and telemetry.tokens_today() >= cap:
        raise LLMError("дневной лимит токенов исчерпан")  # кэш уже проверен выше — он бесплатный
    started = time.perf_counter()
    data: dict | None = None
    for attempt in range(2):
        retryable = True
        try:
            with httpx.Client(timeout=90.0) as client:
                r = client.post(
                    f"{settings.llm_base_url}/chat/completions",
                    headers=_headers(session_id),
                    json=payload,
                )
            if r.status_code == 200:
                body = r.json()
                data = body if isinstance(body, dict) else {}
                break
            last_error = LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            retryable = r.status_code == 429 or r.status_code >= 500
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        if attempt > 0 or not retryable:
            break
        time.sleep(1.5)  # пауза только перед реальной повторной попыткой
    if data is None:
        raise LLMError(str(last_error))

    latency_ms = int((time.perf_counter() - started) * 1000)
    usage = data.get("usage", {})
    telemetry.log_call(
        request_id=request_id, step=step, model=settings.llm_model,
        provider="llm", usage=usage, latency_ms=latency_ms, vehicle_id=vehicle_id,
    )
    data["latency_ms"] = latency_ms
    data["cached"] = False
    if use_cache:
        try:
            with open(_cache_path(cache_key), "w", encoding="utf-8") as fh:
                json.dump({"usage": usage, "raw": data}, fh, ensure_ascii=False)
        except OSError as exc:
            logger.warning("не удалось сохранить ответ модели в кэш: %s", exc)
    return data


def _content(data: dict) -> str:
    try:
        return data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


def content_of(data: dict) -> str:
    return _content(data)


def embed(text: str) -> list[float] | None:
    """Локальные эмбеддинги через Ollama. Возвращает None, если недоступно."""
    # демо работает без сети: даже локальная модель не опрашивается
    if settings.mode in ("hosted", "demo") or settings.embed_provider != "ollama":
        return None
    try:
        with httpx.Client(timeout=20.0) as client:
            r = client.post(
                f"{settings.ollama_base_url}/api/embeddings",
                json={"model": settings.embed_model, "prompt": text},
            )
        if r.status_code != 200:
            return None
        return r.json().get("embedding")
    except Exception:
        return None
