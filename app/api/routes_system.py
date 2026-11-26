"""HTTP-маршруты приложения."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.core import telemetry
from app.core.capabilities import capabilities
from app.core.config import settings

router = APIRouter()


@router.get("/health")
def health() -> dict:
    # в демо модель не вызывается, даже если ключ провайдера прописан в .env
    llm = settings.llm_enabled and settings.mode != "demo"
    return {"status": "ok", "mode": settings.mode, "llm": llm}


@router.get("/api/capabilities")
def api_capabilities() -> dict:
    return capabilities()


# ------------------------------------------------------------------ auth

class LoginIn(BaseModel):
    login: str = "mechanic"
    password: str = ""
    role: str = "mechanic"
    mode: str = "local"


ALLOWED_ROLES = {"mechanic", "manager", "admin"}


@router.post("/api/auth/login")
def login(payload: LoginIn) -> dict:
    # Учётных записей в проекте нет: вход демонстрационный, пароль не проверяется
    role = payload.role if payload.role in ALLOWED_ROLES else "mechanic"
    return {"ok": True, "user": payload.login, "role": role,
            "mode": settings.mode, "verified": False,
            "note": "демо-вход без проверки пароля"}



# ------------------------------------------------------------------ economics

@router.get("/api/economics")
def economics() -> dict:
    return telemetry.summary()


@router.get("/api/economics/calls")
def economics_calls(limit: int = 200) -> dict:
    # отрицательный limit раньше отрезал хвост истории, а не возвращал пусто/всё
    limit = min(max(limit, 1), 1000)
    return {"items": telemetry.calls(limit)}


@router.get("/api/economics/export.xlsx")
def export_xlsx() -> StreamingResponse:
    from importlib import import_module
    import io
    openpyxl = import_module("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Экономика"
    ws.append(["Показатель", "Значение"])
    data = telemetry.summary()
    ws.append(["Вызовов", data["calls"]])
    ws.append(["Входных токенов", data["input_tokens"]])
    ws.append(["Выходных токенов", data["output_tokens"]])
    ws.append(["Стоимость, ₽", data["cost_rub"]])
    ws2 = wb.create_sheet("По шагам")
    ws2.append(["Шаг", "Вызовов", "Стоимость, ₽", "Время, мс"])
    for step, bucket in data["by_step"].items():
        ws2.append([step, bucket["calls"], bucket["cost_rub"], bucket["ms"]])
    ws3 = wb.create_sheet("Вызовы")
    ws3.append(["Время", "Запрос", "Шаг", "Модель", "Вход", "Выход",
                "Рассуждение", "Кэш", "Задержка, мс", "Стоимость, ₽"])
    for c in telemetry.calls(1000):
        ws3.append([c.get("ts"), c.get("request_id"), c.get("step"), c.get("model"),
                    c.get("input_tokens"), c.get("output_tokens"), c.get("reasoning_tokens"),
                    "да" if c.get("cached_response") else "нет",
                    c.get("latency_ms"), c.get("cost_rub")])
    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    headers = {"Content-Disposition": 'attachment; filename="economics.xlsx"'}
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers=headers,
    )
