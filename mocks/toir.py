"""Mock ТОиР: POST /tickets по контракту ТЗ v6, возвращает ticket_id."""
from __future__ import annotations

import itertools
import json
import threading
from typing import List, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.config import settings

router = APIRouter(prefix="/mock/toir", tags=["mock-toir"])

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


class TicketResponse(BaseModel):
    ticket_id: str
    status: str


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
