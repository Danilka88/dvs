"""Телеметрия вызовов моделей и расчёт стоимости по тарифам."""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import threading
from typing import Any

import yaml

from app.core.config import settings

_lock = threading.Lock()
_MAX_BYTES = 5 * 1024 * 1024


def _tariffs() -> dict:
    with open(settings.tariffs_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def cost_rub(input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
    t = _tariffs().get("llm", {})
    cached = min(cached_tokens, input_tokens)
    fresh = max(input_tokens - cached, 0)
    value = (
        fresh / 1000 * float(t.get("input_per_1k", 0))
        + cached / 1000 * float(t.get("cached_input_per_1k", 0))
        + output_tokens / 1000 * float(t.get("output_per_1k", 0))
    )
    return round(value, 6)


def _log_path() -> pathlib.Path:
    return settings.log_dir / "llm_calls.jsonl"


def rotate_if_needed() -> None:
    p = _log_path()
    if p.exists() and p.stat().st_size > _MAX_BYTES:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        p.rename(p.with_name(f"llm_calls.{stamp}.jsonl"))


def log_call(
    *,
    request_id: str,
    step: str,
    model: str,
    provider: str,
    usage: dict[str, Any],
    latency_ms: int,
    cached: bool = False,
    retry_index: int = 0,
    scenario: str = "",
) -> dict:
    input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    reasoning = int(details.get("reasoning_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    computed = cost_rub(input_tokens, output_tokens, cached_tokens)
    record = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "request_id": request_id,
        "scenario": scenario,
        "step": step,
        "retry_index": retry_index,
        "provider": provider,
        "model": model,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
        "latency_ms": latency_ms,
        "cost_rub": 0.0 if cached else computed,
        "saved_rub": computed if cached else 0.0,
        "tariff_version": _tariffs().get("version", "unknown"),
        "cached_response": cached,
    }
    with _lock:
        rotate_if_needed()
        with open(_log_path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def summary() -> dict:
    path = _log_path()
    if not path.exists():
        return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_rub": 0.0, "by_step": {}}
    calls = 0
    tin = tout = 0
    total = 0.0
    saved = 0.0
    by_step: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        calls += 1
        tin += rec.get("input_tokens", 0)
        tout += rec.get("output_tokens", 0)
        total += rec.get("cost_rub", 0.0)
        saved += rec.get("saved_rub", 0.0)
        step = rec.get("step", "?")
        bucket = by_step.setdefault(step, {"calls": 0, "cost_rub": 0.0, "ms": 0})
        bucket["calls"] += 1
        bucket["cost_rub"] = round(bucket["cost_rub"] + rec.get("cost_rub", 0.0), 6)
        bucket["ms"] += rec.get("latency_ms", 0)
    return {
        "calls": calls,
        "input_tokens": tin,
        "output_tokens": tout,
        "cost_rub": round(total, 6),
        "saved_rub": round(saved, 6),
        "by_step": by_step,
    }
