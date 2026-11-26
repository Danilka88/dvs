"""HTTP-маршруты приложения."""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agent import orchestrator, v6
from app.api import legacy_adapter as legacy
from app.core.config import settings
from app.storage import db

router = APIRouter()


# ------------------------------------------------------------------ v6 API

@router.get("/api/v6/vehicles")
def v6_vehicles(query: str = "", status: str = "") -> dict:
    rows = db.rows("SELECT * FROM vehicles ORDER BY name")
    items = []
    for row in rows:
        last = db.one("SELECT * FROM sessions WHERE vehicle_id=? "
                      "ORDER BY checked_at DESC LIMIT 1", (row["id"],))
        if not last:
            continue
        if status and last["status"] != status:
            continue
        if query:
            needle = query.lower()
            hay = f"{row['name']} {row['plate']} {row.get('garage_no','')} {row.get('engine','')}".lower()
            if needle not in hay:
                continue
        items.append({
            "id": row["id"], "name": row["name"], "plate": row["plate"],
            "garage": row.get("garage_no", ""), "make": row.get("make", ""),
            "model": row.get("model", ""), "engine": row.get("engine", ""),
            "fuel": row.get("fuel", ""),
            "last_session": {"session_id": last["session_id"], "status": last["status"],
                             "checked_at": last["checked_at"],
                             "anomaly_type": last["anomaly_type"],
                             "anomaly_title": last["anomaly_title"],
                             "anomaly_score": last["anomaly_score"]},
        })
    return {"items": items, "total": len(items)}


@router.get("/api/v6/vehicles/{vehicle_id}")
def v6_vehicle(vehicle_id: str) -> dict:
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))
    if not vehicle:
        raise HTTPException(404, "vehicle not found")
    vehicle["sessions"] = db.rows(
        "SELECT * FROM sessions WHERE vehicle_id=? ORDER BY checked_at DESC", (vehicle_id,))
    vehicle["tickets"] = db.rows(
        "SELECT ticket_id, session_id, created_at FROM tickets WHERE vehicle_id=? "
        "ORDER BY created_at DESC", (vehicle_id,))
    return vehicle


class V6DiagnoseIn(BaseModel):
    vehicle_id: str
    session_id: str


@router.post("/api/v6/diagnose")
def v6_diagnose(payload: V6DiagnoseIn) -> dict:
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (payload.vehicle_id,))
    if not vehicle:
        raise HTTPException(404, "vehicle not found")
    session = db.one("SELECT * FROM sessions WHERE vehicle_id=? AND session_id=?",
                     (payload.vehicle_id, payload.session_id))
    if not session:
        raise HTTPException(404, "session not found")
    try:
        verdict = v6.build_verdict(vehicle, session)
    except Exception as exc:  # внешний сбой превращаем в понятный HTTP-ответ
        raise HTTPException(502, f"ML недоступен: {exc}") from exc
    return verdict


class V6AskIn(BaseModel):
    vehicle_id: str
    session_id: str = ""
    message: str


@router.post("/api/v6/ask")
def v6_ask(payload: V6AskIn) -> dict:
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (payload.vehicle_id,))
    if not vehicle:
        raise HTTPException(404, "vehicle not found")
    result = None
    if payload.session_id:
        session = db.one("SELECT * FROM sessions WHERE vehicle_id=? AND session_id=?",
                         (payload.vehicle_id, payload.session_id))
        if session:
            result = {k: session[k] for k in
                      ("status", "anomaly_type", "anomaly_title", "anomaly_score", "confidence")}
    return v6.answer_question(vehicle, result, payload.message)


class V6TicketIn(BaseModel):
    vehicle_id: str
    session_id: str
    conclusion: str = ""


@router.post("/api/v6/tickets")
def v6_ticket(payload: V6TicketIn) -> dict:
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (payload.vehicle_id,))
    session = db.one("SELECT * FROM sessions WHERE vehicle_id=? AND session_id=?",
                     (payload.vehicle_id, payload.session_id))
    if not vehicle or not session:
        raise HTTPException(404, "vehicle or session not found")
    try:
        verdict = v6.build_verdict(vehicle, session)
    except Exception as exc:  # внешний сбой превращаем в понятный HTTP-ответ
        raise HTTPException(502, f"ML недоступен: {exc}") from exc
    if not verdict.get("request_allowed"):
        raise HTTPException(409, "для этого статуса заявка не формируется")
    body = v6.ticket_payload(vehicle, session, verdict, payload.conclusion)
    if not body["references"]:
        # выдуманная ссылка «страница 1» хуже отказа: заявка без источника не уходит
        raise HTTPException(409, "в руководстве нет ссылок на процедуру — заявка не сформирована")
    try:
        result = v6.send_ticket(body)
    except Exception as exc:  # внешний сбой превращаем в понятный HTTP-ответ
        raise HTTPException(502, f"ТОиР недоступен: {exc}") from exc
    db.execute("INSERT INTO tickets (id,ticket_id,vehicle_id,session_id,payload,created_at)"
               " VALUES (?,?,?,?,?,?)",
               (db.new_id("tkt"), result["ticket_id"], payload.vehicle_id,
                payload.session_id, json.dumps(body, ensure_ascii=False), db.now()))
    return {"ticket_id": result["ticket_id"], "status": result.get("status", "created"),
            "payload": body}


class V6AgentIn(BaseModel):
    vehicle_id: str
    session_id: str = ""
    message: str
    demo: bool = False


@router.post("/api/v6/agent")
def v6_agent(payload: V6AgentIn) -> dict:
    return orchestrator.run(payload.message, payload.vehicle_id, payload.session_id,
                            use_llm=False if payload.demo else None)


@router.get("/api/v6/summary")
def v6_summary() -> dict:
    # только машины контура v6: старые демо-ТС без проверок не должны раздувать no_session
    rows = db.rows("SELECT * FROM vehicles WHERE id IN (SELECT DISTINCT vehicle_id FROM sessions)")
    counts = {"normal": 0, "anomaly": 0, "check_failed": 0, "no_session": 0}
    priority = []
    for row in rows:
        last = db.one("SELECT * FROM sessions WHERE vehicle_id=? "
                      "ORDER BY checked_at DESC LIMIT 1", (row["id"],))
        if not last:
            counts["no_session"] += 1
            continue
        counts[last["status"]] = counts.get(last["status"], 0) + 1
        if last["status"] == "anomaly":
            priority.append({
                "vehicle_id": row["id"], "name": row["name"], "plate": row["plate"],
                "engine": row.get("engine", ""), "session_id": last["session_id"],
                "score": last["anomaly_score"], "confidence": last["confidence"],
                "type": last["anomaly_type"], "title": last["anomaly_title"],
                "checked_at": last["checked_at"],
            })
    priority.sort(key=lambda item: ((item["score"] or 0) * (item["confidence"] or 0)), reverse=True)
    return {"counts": counts, "priority": priority[:20],
            "tickets": db.one("SELECT COUNT(*) AS n FROM tickets")["n"]}


@router.get("/api/v6/manuals")
def v6_manuals() -> dict:
    from app.rag.manuals import index as manual_index
    # индекс — источник истины: manuals.jsonl лежит в репозитории, ingest мог не запускаться
    rows = {row["id"]: row for row in db.rows("SELECT * FROM manuals")}
    manuals = []
    for item in manual_index.catalog():
        row = rows.get(item["id"], {})
        manuals.append({**item,
                        "pages": row.get("pages") or item["pages"],
                        "file": row.get("file", "")})
    return {"stats": manual_index.stats(), "manuals": manuals}


@router.get("/api/chief")
def chief_summary() -> dict:
    """Сводка для главного механика: та же логика, что /api/v6/summary."""
    return v6_summary()


@router.get("/api/knowledge")
def knowledge_catalog() -> dict:
    """Каталог базы знаний: руководства по двигателям и статистика индекса."""
    from app.rag.manuals import index as manual_index
    rows = {row["id"]: row for row in db.rows("SELECT * FROM manuals")}
    manual_stats = {}
    stats_data = {}
    stats_path = settings.knowledge_dir / "stats.json"
    if stats_path.exists():
        try:
            stats_data = json.loads(stats_path.read_text(encoding="utf-8"))
            manual_stats = {m["id"]: m for m in stats_data.get("manuals", [])}
        except Exception:
            manual_stats = {}
    base_stats = manual_index.stats()
    if stats_data.get("empty_pages") is not None:
        base_stats["empty_pages"] = stats_data["empty_pages"]
    manuals = []
    for item in manual_index.catalog():
        row = rows.get(item["id"], {})
        extra = manual_stats.get(item["id"], {})
        manuals.append({**item,
                        "pages": row.get("pages") or item["pages"],
                        "file": row.get("file", extra.get("file", "")),
                        "chunks": extra.get("chunks", item.get("chunks"))})
    by_engine: dict[str, list[str]] = {}
    for item in manuals:
        for engine in item.get("engines", []):
            by_engine.setdefault(engine, []).append(item["title"])
    return {"stats": base_stats, "manuals": manuals, "by_engine": by_engine}


@router.get("/api/v6/page/{manual_id:path}/{page}")
def v6_page(manual_id: str, page: int) -> dict:
    from urllib.parse import unquote
    from app.rag.manuals import index as manual_index
    # обозначение «ЗМЗ-40904/40905 РЭ» содержит «/»: path-конвертер и unquote его сохраняют
    manual_id = unquote(manual_id)
    chunks = manual_index.page(manual_id, page)
    if not chunks:
        # пришло обозначение документа, а не внутренний id
        for chunk in manual_index.chunks:
            if chunk["manual"] == manual_id:
                chunks = manual_index.page(chunk["manual_id"], page)
                break
    if not chunks:
        raise HTTPException(404, "page not found")
    return {"manual_id": manual_id, "page": page, "chunks": chunks}



# ------------------------------------------------------------------ demo

DEMO_FEATURES = {
    "vibration_mm_s": 7.8, "oil_pressure_kpa": 210,
    "compression_bar": [24.1, 23.8, 22.9, 24.0],
    "coolant_temp_c": 96, "noise_db": 88,
}


@router.get("/api/demo/scenarios")
def demo_scenarios() -> dict:
    return {"items": [
        {"id": "knock", "title": "Стук в двигателе", "seconds": 90,
         "text": "ML-ответ → объяснение → процедура со страницей → вопросы → заявка"},
        {"id": "new-vehicle", "title": "Новый автомобиль", "seconds": 60,
         "text": "клон марки и модели: что проверить сразу"},
        {"id": "photo", "title": "Фото детали", "seconds": 70,
         "text": "снимок генератора и шильдика → распознавание → каталог"},
    ]}


@router.post("/api/demo/run")
def demo_run(vehicle_id: str = "") -> dict:
    # Демо работает на реальных данных заказчика: берём последнюю проверку из Mock ML
    if not vehicle_id:
        row = db.one("SELECT vehicle_id FROM sessions ORDER BY checked_at DESC LIMIT 1")
        vehicle_id = row["vehicle_id"] if row else ""
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))
    if not vehicle:
        raise HTTPException(404, "vehicle not found")
    session = legacy.latest_session(vehicle_id)
    if not session:
        raise HTTPException(409, "у этой машины нет записи акустической диагностики")
    diagnosis_id, blocks = legacy.store(vehicle, session, demo=True)
    blocks["cost"] = {"rub": 0.0}
    db.save_diagnosis(diagnosis_id, f"demo-{session['session_id']}", vehicle_id, blocks)
    return {"diagnosis_id": diagnosis_id, "blocks": blocks}
