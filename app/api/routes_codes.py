"""Справочник кодов SPN/FMI с привязкой к двигателю и VIN."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException

from app.storage import db

router = APIRouter()


def _split(value: str) -> list[str]:
    return [part.strip() for part in (value or "").split(";") if part.strip()]


def _row(row: dict, vehicle: dict | None) -> dict:
    engines = _split(row.get("engines", ""))
    prefixes = _split(row.get("vin_prefixes", ""))
    engine_match = None
    vin_match = None
    if vehicle:
        engine = (vehicle.get("engine") or "").strip().lower()
        engine_match = bool(engine and any(engine == item.lower() for item in engines)) \
            if engines else None
        vin = (vehicle.get("vin") or "").strip().upper()
        if prefixes and vin:
            vin_match = any(vin.startswith(prefix.upper()) for prefix in prefixes)
    applicability = "catalog"
    if vehicle:
        if engine_match is False:
            applicability = "engine_mismatch"
        elif vin_match is False:
            applicability = "vin_mismatch"
        elif engine_match or vin_match:
            applicability = "confirmed"
        else:
            applicability = "unknown"
    return {
        "id": row["id"], "spn": row.get("spn"), "fmi": row.get("fmi"),
        "code": row.get("code"), "title": row.get("title"),
        "description": row.get("description"), "severity": row.get("severity"),
        "actions": [item for item in (row.get("actions") or "").split(";") if item.strip()],
        "source_id": row.get("source_id"), "page": row.get("page"),
        "engines": engines, "vin_prefixes": prefixes, "status": row.get("status"),
        "version": row.get("version"), "applicability": applicability,
        "engine_match": engine_match, "vin_match": vin_match,
    }


@router.get("/api/fault-codes")
def fault_codes(spn: Optional[int] = None, fmi: Optional[int] = None,
                vehicle_id: str = "", limit: int = 50) -> dict:
    limit = min(max(limit, 1), 200)
    params: tuple = ()
    if spn is not None and fmi is not None:
        sql = ("SELECT * FROM fault_codes WHERE status='active' AND spn=? AND fmi=?"
               " ORDER BY spn, fmi LIMIT ?")
        params = (spn, fmi, limit)
    elif spn is not None:
        sql = ("SELECT * FROM fault_codes WHERE status='active' AND spn=?"
               " ORDER BY spn, fmi LIMIT ?")
        params = (spn, limit)
    elif fmi is not None:
        sql = ("SELECT * FROM fault_codes WHERE status='active' AND fmi=?"
               " ORDER BY spn, fmi LIMIT ?")
        params = (fmi, limit)
    else:
        sql = "SELECT * FROM fault_codes WHERE status='active' ORDER BY spn, fmi LIMIT ?"
        params = (limit,)
    rows = db.rows(sql, params)
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,)) if vehicle_id else None
    items = [_row(row, vehicle) for row in rows]
    if vehicle:
        items = [item for item in items if item["applicability"] != "engine_mismatch"]
    return {"items": items, "total": len(items),
            "catalog": (db.one("SELECT COUNT(*) AS n FROM fault_codes WHERE status='active'") or {}).get("n", 0),
            "vehicle_id": vehicle_id}


@router.get("/api/fault-codes/{code_id}")
def fault_code(code_id: str, vehicle_id: str = "") -> dict:
    row = db.one("SELECT * FROM fault_codes WHERE id=?", (code_id,))
    if not row:
        raise HTTPException(404, "fault code not found")
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,)) if vehicle_id else None
    return _row(row, vehicle)
