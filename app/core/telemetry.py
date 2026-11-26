"""Телеметрия вызовов моделей и расчёт стоимости по тарифам."""
from __future__ import annotations

import datetime as dt
import json
import logging
import pathlib
import threading
from typing import Any

import yaml

from app.core.config import settings

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_MAX_BYTES = 5 * 1024 * 1024


def _tariffs() -> dict:
    try:
        with open(settings.tariffs_path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError):
        return {}  # тариф может отсутствовать — диагностика не должна падать
    return data if isinstance(data, dict) else {}


def cost_rub(input_tokens: int, output_tokens: int, cached_tokens: int = 0,
             tariffs: dict | None = None) -> float:
    data = tariffs if isinstance(tariffs, dict) else _tariffs()
    t = data.get("llm") or {}
    cached = min(cached_tokens, input_tokens)
    fresh = max(input_tokens - cached, 0)
    value = (
        fresh / 1000 * float(t.get("input_per_1k") or 0)
        + cached / 1000 * float(t.get("cached_input_per_1k") or 0)
        + output_tokens / 1000 * float(t.get("output_per_1k") or 0)
    )
    return round(value, 6)


def _log_path() -> pathlib.Path:
    return settings.log_dir / "llm_calls.jsonl"


def rotate_if_needed() -> None:
    p = _log_path()
    try:
        if not p.exists() or p.stat().st_size <= _MAX_BYTES:
            return
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        p.rename(p.with_name(f"llm_calls.{stamp}.jsonl"))
    except OSError as exc:
        logger.warning("не удалось повернуть журнал вызовов: %s", exc)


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
    vehicle_id: str = "",
) -> dict:
    input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    reasoning = int(details.get("reasoning_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    tariffs = _tariffs()
    computed = cost_rub(input_tokens, output_tokens, cached_tokens, tariffs)
    record = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "request_id": request_id,
        "scenario": scenario,
        "vehicle_id": vehicle_id,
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
        "tariff_version": tariffs.get("version", "unknown"),
        "cached_response": cached,
    }
    with _lock:
        rotate_if_needed()
        with open(_log_path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _log_files() -> list[pathlib.Path]:
    files = [p for p in settings.log_dir.glob("llm_calls*.jsonl") if p.is_file()]
    return sorted(files, key=lambda p: p.name)


def calls(limit: int = 200) -> list[dict]:
    records: list[dict] = []
    for path in _log_files():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    records.sort(key=lambda r: r.get("ts", ""), reverse=True)
    return records[:limit]


def summary() -> dict:
    empty = {"calls": 0, "input_tokens": 0, "output_tokens": 0,
             "cost_rub": 0.0, "saved_rub": 0.0, "by_step": {}, "by_vehicle": {}}
    files = [p for p in _log_files() if p.exists()]
    if not files:
        return empty
    calls = 0
    tin = tout = 0
    total = 0.0
    saved = 0.0
    by_step: dict[str, dict] = {}
    by_vehicle: dict[str, dict] = {}
    for file_path in files:
        try:
            content = file_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in content.splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            calls += 1
            tin += rec.get("input_tokens", 0)
            tout += rec.get("output_tokens", 0)
            total += rec.get("cost_rub", 0.0)
            saved += rec.get("saved_rub", 0.0)
            step = rec.get("step", "?")
            bucket = by_step.setdefault(step, {"calls": 0, "cost_rub": 0.0, "ms": 0, "tokens": 0})
            bucket["calls"] += 1
            bucket["cost_rub"] = round(bucket["cost_rub"] + rec.get("cost_rub", 0.0), 6)
            bucket["ms"] += rec.get("latency_ms", 0)
            bucket["tokens"] += rec.get("input_tokens", 0) + rec.get("output_tokens", 0)
            vehicle = rec.get("vehicle_id") or ""
            if vehicle:
                vb = by_vehicle.setdefault(vehicle, {"calls": 0, "cost_rub": 0.0,
                                                     "tokens": 0, "last_ts": ""})
                vb["calls"] += 1
                vb["cost_rub"] = round(vb["cost_rub"] + rec.get("cost_rub", 0.0), 6)
                vb["tokens"] += rec.get("input_tokens", 0) + rec.get("output_tokens", 0)
                vb["last_ts"] = max(vb["last_ts"], str(rec.get("ts", "")))
    return {
        "calls": calls,
        "input_tokens": tin,
        "output_tokens": tout,
        "cost_rub": round(total, 6),
        "saved_rub": round(saved, 6),
        "by_step": by_step,
        "by_vehicle": by_vehicle,
    }


def tokens_today() -> int:
    """Сколько токенов уже израсходовано за текущие сутки (UTC) — для дневного лимита."""
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    total = 0
    for file_path in _log_files():
        try:
            content = file_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in content.splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or not str(rec.get("ts", "")).startswith(today):
                continue
            total += int(rec.get("input_tokens") or 0) + int(rec.get("output_tokens") or 0)
    return total
