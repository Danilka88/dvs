"""Mock ML API НейроДВС: POST /diagnose по контракту ТЗ v6."""
from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.config import settings

router = APIRouter(prefix="/mock/ml", tags=["mock-ml"])

_DATA = None


def _data() -> dict:
    global _DATA
    if _DATA is None:
        path = settings.root / "data" / "seeds" / "vehicles.json"
        _DATA = json.loads(path.read_text(encoding="utf-8"))
    return _DATA


class DiagnoseRequest(BaseModel):
    vehicle_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


class DiagnoseResponse(BaseModel):
    vehicle_id: str
    session_id: str
    status: str
    anomaly_type: Optional[str]
    anomaly_title: Optional[str]
    anomaly_score: Optional[float]
    confidence: Optional[float]
    signal_quality: str
    description: str
    model_version: str


@router.get("/health")
def health() -> dict:
    data = _data()
    sessions = sum(len(v["sessions"]) for v in data["vehicles"])
    return {"status": "ok", "service": "mock-ml", "vehicles": len(data["vehicles"]), "sessions": sessions}


@router.post("/diagnose", response_model=DiagnoseResponse)
def diagnose(req: DiagnoseRequest) -> dict:
    data = _data()
    vehicle = next((v for v in data["vehicles"] if v["vehicle_id"] == req.vehicle_id), None)
    if vehicle is None:
        raise HTTPException(status_code=404, detail="vehicle_id not found")
    session = next((s for s in vehicle["sessions"] if s["session_id"] == req.session_id), None)
    if session is None:
        raise HTTPException(status_code=404, detail="session_id not found for this vehicle_id")
    return session
