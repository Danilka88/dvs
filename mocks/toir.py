"""Mock ТОиР: POST /tickets по контракту ТЗ v6, возвращает ticket_id."""
from __future__ import annotations

import itertools
import json
import threading
from typing import List, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.core.config import settings

router = APIRouter(prefix="/mock/toir", tags=["mock-toir"])

# Прежние имена полей заявки. Действует контракт раздела 5 ТЗ v6, старые поля → 418.
LEGACY_FIELDS = ("fault_id", "diagnosis", "priority", "works", "parts", "source_pages")
LEGACY_REFERENCE_FIELDS = ("document", "page")
LEGACY_DETAIL = ("Я чайник. Заявка собрана по прежней схеме, действует контракт из раздела 5 "
                 "ТЗ версии 6. Механик заварил чай и ждёт заявку по ТЗ.")


def legacy_fields(body) -> list[str]:
    """Имена полей старого контракта, найденные в теле заявки."""
    if not isinstance(body, dict):
        return []
    found = [key for key in LEGACY_FIELDS if key in body]
    refs = body.get("references")
    for item in refs if isinstance(refs, list) else []:
        if isinstance(item, dict):
            found += [key for key in LEGACY_REFERENCE_FIELDS if key in item and key not in found]
    return found


class LegacyTicket(Exception):
    """Заявка собрана по старой схеме — отвечаем 418, даже если новые поля тоже переданы."""

    def __init__(self, fields: list[str]) -> None:
        super().__init__(", ".join(fields))
        self.fields = fields


_counter = itertools.count(1)
_lock = threading.Lock()
_tickets: list[dict] = []
_index = None


def _vehicle_index() -> dict:
    global _index
    if _index is None:
        data = json.loads((settings.root / "data" / "seeds" / "vehicles.json").read_text(encoding="utf-8"))
        _index = {v["vehicle_id"]: {s["session_id"] for s in v["sessions"]} for v in data["vehicles"]}
    return _index


class Reference(BaseModel):
    manual: str = Field(min_length=1)
    pdf_page: int = Field(ge=1)


class TicketRequest(BaseModel):
    vehicle_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    anomaly_type: str = Field(pattern=r"^F(0[1-9]|1[0-4])$")
    conclusion: str = Field(min_length=1)
    urgency: Literal["low", "medium", "high"]
    operations: List[str] = Field(min_length=1)
    spare_parts: List[str]
    references: List[Reference] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy(cls, data):
        found = legacy_fields(data)
        if found:
            raise LegacyTicket(found)
        return data


class TicketResponse(BaseModel):
    ticket_id: str
    status: Literal["created"]


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "mock-toir", "tickets": len(_tickets)}


@router.post("/tickets", response_model=TicketResponse, status_code=201)
def create_ticket(req: TicketRequest) -> dict:
    index = _vehicle_index()
    if req.vehicle_id not in index:
        raise HTTPException(status_code=404, detail="vehicle_id not found")
    if req.session_id not in index[req.vehicle_id]:
        raise HTTPException(status_code=404, detail="session_id not found for this vehicle_id")
    with _lock:
        ticket_id = f"TKT-{next(_counter):04d}"
        _tickets.append({"ticket_id": ticket_id, **req.model_dump()})
    return {"ticket_id": ticket_id, "status": "created"}
