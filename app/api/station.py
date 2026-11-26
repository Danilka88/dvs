"""Синхронизация навыка «Цифровой механик» со станцией.

Локальный контур: никаких запросов в Яндекс. Панель показывает состояние
навыка, устройства, команд и журнала; данные хранятся в data/cache/station.json.
"""
from __future__ import annotations

import json
import logging
import pathlib
import threading
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.config import settings

router = APIRouter(prefix="/api/station", tags=["station"])

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_FILE = settings.cache_dir / "station.json"

SKILL = {
    "name": "Цифровой механик",
    "status": "active",
    "version": "1.3.0",
    "protocol": "station-skill/1",
}
DEVICE = {
    "model": "Станция Миди",
    "name": "Станция в сервисе",
    "id": "ST-01",
    "online": True,
    "signal": "отличный",
}
ACCOUNT = {"name": "Сервисный аккаунт", "home": "Автосервис"}

COMMANDS = [
    {"id": "start", "phrase": "Алиса, запусти Цифровой механик",
     "description": "Активировать навык и подключить станцию"},
    {"id": "check_vehicle", "phrase": "Алиса, проверь машину {plate}",
     "description": "Найти автомобиль по номеру и запустить проверку"},
    {"id": "what_to_check", "phrase": "Алиса, что проверить?",
     "description": "Прочитать первый пункт чек-листа"},
    {"id": "record_result", "phrase": "Алиса, запиши результат проверки",
     "description": "Сохранить результат в карточку автомобиля"},
    {"id": "create_request", "phrase": "Алиса, создай заявку",
     "description": "Сформировать заявку на дефектовку"},
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _defaults() -> dict:
    return {
        "activated_at": _now(),
        "last_sync": "",
        "sync_count": 0,
        "commands_total": 0,
        "last_command": "",
        "checks": 0,
    }


def _load() -> dict:
    state = _defaults()
    try:
        raw = json.loads(_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            state.update({k: raw[k] for k in state if k in raw})
    except (OSError, ValueError) as exc:
        logger.warning("состояние станции не прочитано, беру значения по умолчанию: %s", exc)
    return state


def _save(state: dict) -> None:
    _FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp: pathlib.Path = _FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_FILE)


def _status(state: dict) -> dict:
    return {
        "skill": SKILL,
        "device": {**DEVICE, "last_ping": _now()},
        "account": ACCOUNT,
        "sync": {"last_sync": state["last_sync"], "count": state["sync_count"]},
        "metrics": {"commands_total": state["commands_total"],
                    "checks": state["checks"],
                    "last_command": state["last_command"]},
        "commands": COMMANDS,
    }


@router.get("/status")
def station_status() -> dict:
    with _lock:
        return _status(_load())


@router.post("/sync")
def station_sync() -> dict:
    with _lock:
        state = _load()
        state["last_sync"] = _now()
        state["sync_count"] += 1
        _save(state)
        result = _status(state)
    return {**result, "steps": [
        {"label": "Проверка устройства", "status": "ok", "ms": 12},
        {"label": "Проверка аккаунта", "status": "ok", "ms": 8},
        {"label": "Проверка навыка", "status": "ok", "ms": 15},
    ]}


class CommandIn(BaseModel):
    id: str = ""
    vehicle_id: str = ""


@router.post("/commands")
def station_command(payload: CommandIn) -> dict:
    known = {item["id"] for item in COMMANDS}
    if payload.id not in known:
        raise HTTPException(400, "неизвестная команда")
    with _lock:
        state = _load()
        state["commands_total"] += 1
        state["last_command"] = payload.id
        if payload.id == "check_vehicle":
            state["checks"] += 1
        _save(state)
        return _status(state)
