"""HTTP API «Цифрового механика»."""
from __future__ import annotations

from typing import Optional

import json
import os
import re
import time

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.agent import orchestrator, pipeline, v6
from app.api import ingest
from app.api import legacy_adapter as legacy
from app.api import station
from app.rag import page_images
from mocks import ml as mock_ml, toir as mock_toir
from app.llm import vision
from app.core import telemetry
from app.core.capabilities import capabilities
from app.core.config import settings
from app.storage import db

app = FastAPI(title="Цифровой механик", version="0.1.0")
app.include_router(mock_ml.router)
app.include_router(mock_toir.router)
app.include_router(station.router)


@app.exception_handler(mock_toir.LegacyTicket)
async def _legacy_ticket(_request: Request, exc: mock_toir.LegacyTicket):
    return JSONResponse(status_code=418,
                        content={"detail": mock_toir.LEGACY_DETAIL, "legacy_fields": exc.fields})


@app.exception_handler(RequestValidationError)
async def _legacy_ticket_contract(request: Request, exc: RequestValidationError):
    """Старая схема заявки → 418 «чайник», а не обычная 422 по ТЗ v6."""
    if request.url.path.rstrip("/").endswith("/mock/toir/tickets"):
        found = mock_toir.legacy_fields(exc.body)
        if found:
            return JSONResponse(status_code=418,
                                content={"detail": mock_toir.LEGACY_DETAIL, "legacy_fields": found})
    return await request_validation_exception_handler(request, exc)


def _json_dict(value) -> dict:
    """Блоки диагноза из БД: повреждённый JSON не должен ронять список машин."""
    if isinstance(value, dict):
        return value
    try:
        data = json.loads(value) if isinstance(value, str) else {}
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


@app.on_event("startup")
def _startup() -> None:
    db.init()


@app.get("/health")
def health() -> dict:
    # в демо модель не вызывается, даже если ключ провайдера прописан в .env
    llm = settings.llm_enabled and settings.mode != "demo"
    return {"status": "ok", "mode": settings.mode, "llm": llm}


@app.get("/api/capabilities")
def api_capabilities() -> dict:
    return capabilities()


# ------------------------------------------------------------------ auth

class LoginIn(BaseModel):
    login: str = "mechanic"
    password: str = ""
    role: str = "mechanic"
    mode: str = "local"


ALLOWED_ROLES = {"mechanic", "manager", "admin"}


@app.post("/api/auth/login")
def login(payload: LoginIn) -> dict:
    # Учётных записей в проекте нет: вход демонстрационный, пароль не проверяется
    role = payload.role if payload.role in ALLOWED_ROLES else "mechanic"
    return {"ok": True, "user": payload.login, "role": role,
            "mode": settings.mode, "verified": False,
            "note": "демо-вход без проверки пароля"}


# ------------------------------------------------------------------ v6 API

@app.get("/api/v6/vehicles")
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


@app.get("/api/v6/vehicles/{vehicle_id}")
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


@app.post("/api/v6/diagnose")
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
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"ML недоступен: {exc}") from exc
    return verdict


class V6AskIn(BaseModel):
    vehicle_id: str
    session_id: str = ""
    message: str


@app.post("/api/v6/ask")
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


@app.post("/api/v6/tickets")
def v6_ticket(payload: V6TicketIn) -> dict:
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (payload.vehicle_id,))
    session = db.one("SELECT * FROM sessions WHERE vehicle_id=? AND session_id=?",
                     (payload.vehicle_id, payload.session_id))
    if not vehicle or not session:
        raise HTTPException(404, "vehicle or session not found")
    try:
        verdict = v6.build_verdict(vehicle, session)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"ML недоступен: {exc}") from exc
    if not verdict.get("request_allowed"):
        raise HTTPException(409, "для этого статуса заявка не формируется")
    body = v6.ticket_payload(vehicle, session, verdict, payload.conclusion)
    if not body["references"]:
        # выдуманная ссылка «страница 1» хуже отказа: заявка без источника не уходит
        raise HTTPException(409, "в руководстве нет ссылок на процедуру — заявка не сформирована")
    try:
        result = v6.send_ticket(body)
    except Exception as exc:  # noqa: BLE001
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


@app.post("/api/v6/agent")
def v6_agent(payload: V6AgentIn) -> dict:
    return orchestrator.run(payload.message, payload.vehicle_id, payload.session_id,
                            use_llm=False if payload.demo else None)


@app.get("/api/v6/summary")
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


@app.get("/api/v6/manuals")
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


@app.get("/api/chief")
def chief_summary() -> dict:
    """Сводка для главного механика: та же логика, что /api/v6/summary."""
    return v6_summary()


@app.get("/api/knowledge")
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


@app.get("/api/v6/page/{manual_id:path}/{page}")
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


# ------------------------------------------------------------------ vehicles

@app.get("/api/vehicles")
def vehicles() -> dict:
    items = legacy.fleet_items()
    today = db.now()[:10]
    sent = db.one("SELECT COUNT(*) AS n FROM tickets WHERE created_at LIKE ?", (today + "%",)) or {"n": 0}
    def needs_attention(item: dict) -> bool:
        last = item.get("last_diagnosis") or {}
        return last.get("risk") in ("high", "medium") or last.get("status") == "check_failed"

    return {"items": items, "total": len(items), "sent_today": sent["n"],
            "attention": sum(1 for i in items if needs_attention(i))}


@app.get("/api/vehicles/{vehicle_id}")
def vehicle(vehicle_id: str) -> dict:
    payload = legacy.vehicle_payload(vehicle_id)
    if not payload:
        raise HTTPException(404, "vehicle not found")
    return payload


@app.post("/api/vehicles")
def create_vehicle(payload: dict) -> dict:
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise HTTPException(400, "поле name обязательно")
    vid = payload.get("id") or db.new_id("veh")
    if not isinstance(vid, str) or not vid.strip():
        raise HTTPException(400, "id должен быть непустой строкой")
    # существующую машину не затираем частичным payload: новые поля (vin, is_demo)
    # иначе потерялись бы при повторном создании с тем же id
    existing = db.one("SELECT * FROM vehicles WHERE id=?", (vid,))
    body = {**existing, **payload, "id": vid, "name": name.strip()} if existing \
        else dict(payload, id=vid, name=name.strip())
    if not existing:
        # всё, что создано в демо-режиме, — демо-данные; в local это настоящая запись
        body.setdefault("is_demo", 1 if settings.mode == "demo" else 0)
    for key in ("year", "mileage"):
        if body.get(key) is None:
            continue
        try:
            body[key] = int(body[key])
        except (TypeError, ValueError):
            raise HTTPException(400, f"{key} должно быть числом")
    db.save_vehicle(body)
    return {"id": vid, "updated": bool(existing)}


# ------------------------------------------------------------------ inspections / diagnosis

class InspectionIn(BaseModel):
    vehicle_id: str = ""
    features: dict = {}


@app.post("/api/inspections")
def create_inspection(payload: InspectionIn) -> dict:
    payload_dict = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    if not (payload_dict.get("vehicle_id") or "").strip():
        raise HTTPException(422, "vehicle_id обязателен")
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (payload_dict["vehicle_id"],))
    if not vehicle:
        raise HTTPException(404, "vehicle not found")
    session_id = payload_dict.get("session_id") or ""
    session = legacy.session_by_id(vehicle["id"], session_id) if session_id else legacy.latest_session(vehicle["id"])
    if not session:
        raise HTTPException(409, "у этой машины нет записи акустической диагностики")
    diagnosis_id, blocks = legacy.store(vehicle, session)
    return {"diagnosis_id": diagnosis_id, "inspection_id": f"v6-{session['session_id']}", "blocks": blocks}


class InspectionRunIn(BaseModel):
    vehicle_id: str = ""
    session_id: str = ""
    demo: bool = False
    force: bool = False


def _inspection_refusal(code: str, message: str) -> HTTPException:
    return HTTPException(409, detail={"code": code, "message": message})


def _log_inspection_run(vehicle_id: str, session_id: str, diagnosis_id: str,
                        mode: str, outcome: str, started: float) -> int:
    duration = int((time.monotonic() - started) * 1000)
    db.save_inspection_run(vehicle_id=vehicle_id, session_id=session_id,
                           diagnosis_id=diagnosis_id, mode=mode, outcome=outcome,
                           duration_ms=duration)
    return duration


@app.post("/api/inspections/run")
def run_inspection(payload: InspectionRunIn) -> dict:
    """Провести проверку: построить (или пересобрать) заключение по записи ML.

    Без `force` уже готовое заключение переиспользуется — открытие карточки не
    плодит диагнозы. Кнопка «Провести проверку» передаёт `force=true`: тот же
    диагноз пересобирается на месте, без дублей в истории.
    """
    data = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    vehicle_id = (data.get("vehicle_id") or "").strip()
    if not vehicle_id:
        raise HTTPException(422, "vehicle_id обязателен")
    started = time.monotonic()
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))
    if not vehicle:
        raise HTTPException(404, "vehicle not found")
    session_id = (data.get("session_id") or "").strip()
    session = legacy.session_by_id(vehicle_id, session_id) if session_id \
        else legacy.latest_session(vehicle_id)
    if not session:
        _log_inspection_run(vehicle_id, "", "", "demo" if data.get("demo") else "live",
                            "no_session", started)
        raise _inspection_refusal(
            "no_session",
            "У этой машины нет записи акустической диагностики: вердикт без неё не строится.")
    if session["status"] == "check_failed":
        _log_inspection_run(vehicle_id, session["session_id"], "",
                            "demo" if data.get("demo") else "live", "check_failed", started)
        raise _inspection_refusal(
            "check_failed",
            "Запись непригодна: ML не смог разобрать сигнал. Нужна новая запись.")
    demo = bool(data.get("demo")) or settings.mode == "demo"
    force = bool(data.get("force"))
    mode = "demo" if demo else "live"
    with db.inspection_lock:
        stored = db.diagnosis_for_session(vehicle_id, session["session_id"])
        fresh = stored and str((stored.get("blocks") or {}).get("session_id") or "") \
            == session["session_id"]
        if fresh and not force:
            blocks = pipeline.enrich(stored["blocks"], vehicle_id)
            db.complete_inspection_requests(vehicle_id)
            duration = _log_inspection_run(vehicle_id, session["session_id"],
                                           stored["id"], mode, "reused", started)
            return {"diagnosis_id": stored["id"],
                    "inspection_id": stored.get("inspection_id") or f"v6-{session['session_id']}",
                    "session_id": session["session_id"], "status": session["status"],
                    "reused": True, "updated": False, "duration_ms": duration,
                    "checks": len(blocks.get("checklist") or []), "blocks": blocks,
                    "workflow": legacy.workflow_for(vehicle, session)}
        diagnosis_id = stored["id"] if fresh else db.new_id("diag")
        try:
            blocks = legacy.verdict_blocks(vehicle, session, demo=demo)
        except Exception as exc:  # noqa: BLE001 — сбой ML/индекса не должен врать вердиктом
            _log_inspection_run(vehicle_id, session["session_id"], diagnosis_id,
                                mode, "error", started)
            raise HTTPException(503, detail={
                "code": "diagnosis_failed",
                "message": "Не удалось построить заключение: сервис диагностики не ответил."}) from exc
        if demo:
            blocks["cost"] = {"rub": 0.0}
        db.save_diagnosis(diagnosis_id, f"v6-{session['session_id']}", vehicle_id, blocks)
        db.complete_inspection_requests(vehicle_id)
        duration = _log_inspection_run(vehicle_id, session["session_id"], diagnosis_id,
                                       mode, "updated" if fresh else "created", started)
        blocks = pipeline.enrich(blocks, vehicle_id)
        return {"diagnosis_id": diagnosis_id,
                "inspection_id": f"v6-{session['session_id']}",
                "session_id": session["session_id"], "status": session["status"],
                "reused": False, "updated": bool(fresh), "duration_ms": duration,
                "checks": len(blocks.get("checklist") or []), "blocks": blocks,
                "workflow": legacy.workflow_for(vehicle, session)}


@app.post("/api/vehicles/{vehicle_id}/inspection-requests")
def request_inspection(vehicle_id: str) -> dict:
    """Запросить новую запись ML для машины, у которой проверки ещё не было."""
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))
    if not vehicle:
        raise HTTPException(404, "vehicle not found")
    last = legacy.latest_session(vehicle_id)
    if last and last["status"] != "check_failed":
        raise HTTPException(409, detail={
            "code": "session_exists",
            "message": "У машины уже есть пригодная запись — нажмите «Провести проверку»."})
    row, created = db.create_inspection_request(vehicle_id)
    return {"request_id": row["id"], "status": row["status"],
            "created_at": row["created_at"], "created": created}


@app.get("/api/diagnosis/{diagnosis_id}")
def get_diagnosis(diagnosis_id: str) -> dict:
    row = db.get_diagnosis(diagnosis_id)
    if not row:
        raise HTTPException(404, "diagnosis not found")
    return {"diagnosis_id": diagnosis_id, "vehicle_id": row["vehicle_id"],
            "blocks": pipeline.enrich(row["blocks"], row["vehicle_id"])}


class AnswersIn(BaseModel):
    answers: dict = {}


@app.post("/api/diagnosis/{diagnosis_id}/answers")
def post_answers(diagnosis_id: str, payload: AnswersIn) -> dict:
    row = db.get_diagnosis(diagnosis_id)
    if not row:
        raise HTTPException(404, "diagnosis not found")
    blocks = row["blocks"]
    answers = payload.answers
    diagnosis = blocks.get("diagnosis")
    if not isinstance(diagnosis, dict):
        raise HTTPException(409, "диагноз повреждён — повторите осмотр")
    diff = []
    changed = 0
    for question in blocks.get("questions", []):
        qid = question.get("id")
        if qid is None or qid not in answers:
            continue
        previous = question.get("answer")
        diff.append({"question": question.get("text", ""), "answer": answers[qid]})
        question["answered"] = True
        question["answer"] = answers[qid]
        if previous != answers[qid]:
            changed += 1
    if diff and changed:
        # уверенность растёт только за новые ответы на реальные вопросы, а не за сам факт POST
        diagnosis["confidence"] = round(min(0.95, diagnosis.get("confidence", 0.5) + 0.05 * changed), 2)
        blocks["diff"] = {"changed": True, "items": diff,
                          "note": f"Учтено новых ответов: {changed}. Уверенность повышена."}
    elif diff:
        blocks["diff"] = {"changed": False, "items": diff,
                          "note": "Эти ответы уже учтены — уверенность не меняется."}
    elif answers:
        blocks["diff"] = {"changed": False, "items": [],
                          "note": "Ответы не сопоставлены с вопросами этого диагноза."}
    db.save_diagnosis(diagnosis_id, row["inspection_id"], row["vehicle_id"], blocks)
    return {"diagnosis_id": diagnosis_id, "blocks": blocks}


class CheckIn(BaseModel):
    action: str
    done: bool = True
    comment: str = ""
    result: str = ""
    author: str = "Мастер"


class CheckAddIn(BaseModel):
    action: str
    detail: str = ""
    norm: str = ""
    page: int = 0
    source_id: str = ""
    source: str = ""
    scope: str = ""


@app.post("/api/diagnosis/{diagnosis_id}/checks")
def set_check(diagnosis_id: str, payload: CheckIn) -> dict:
    row = db.get_diagnosis(diagnosis_id)
    if not row:
        raise HTTPException(404, "diagnosis not found")
    blocks = row["blocks"]
    updated = False
    for item in blocks.get("checklist", []):
        if item.get("action") == payload.action:
            item["done"] = payload.done
            item["comment"] = (payload.comment or "").strip()[:600]
            item["result"] = (payload.result or "")[:20]
            item["author"] = (payload.author or "Мастер").strip()[:80]
            item["reported_at"] = db.now()
            updated = True
    if not updated:
        raise HTTPException(404, "checklist item not found")
    db.save_diagnosis(diagnosis_id, row["inspection_id"], row["vehicle_id"], blocks)
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (row["vehicle_id"],))
    session = legacy.session_by_id(row["vehicle_id"], blocks.get("session_id", ""))
    workflow = legacy.workflow_for(vehicle, session) if vehicle and session else None
    return {"ok": True, "diagnosis_id": diagnosis_id, "action": payload.action,
            "done": payload.done, "comment": (payload.comment or "").strip()[:600],
            "result": (payload.result or "")[:20], "author": (payload.author or "Мастер")[:80],
            "workflow": workflow}


@app.post("/api/diagnosis/{diagnosis_id}/checks/add")
def add_check(diagnosis_id: str, payload: CheckAddIn) -> dict:
    """Добавить пункт из руководства в чек-лист (сохраняется в диагнозе).

    Без сохранения такой пункт жил бы только в браузере: после перезагрузки
    исчезал, а цепочка этапов считала проверки завершёнными раньше времени.
    """
    row = db.get_diagnosis(diagnosis_id)
    if not row:
        raise HTTPException(404, "diagnosis not found")
    action = (payload.action or "").strip()
    if not action:
        raise HTTPException(400, "пустой текст проверки")
    blocks = row["blocks"]
    checklist = blocks.setdefault("checklist", [])
    scope = payload.scope if payload.scope in ("vehicle", "model") else "model"
    added = not any(item.get("action") == action[:160] for item in checklist)
    if added:
        checklist.append({
            "action": action[:160],
            "full": action[:400],
            "detail": (payload.detail or "").strip()[:400],
            "norm": (payload.norm or "").strip()[:200],
            "numbers": [],
            "source": (payload.source or ("Документы машины" if scope == "vehicle"
                                          else "Руководство двигателя")).strip()[:120],
            "scope": scope,
            "source_id": (payload.source_id or "").strip()[:120],
            "page": max(int(payload.page or 0), 0),
            "minutes": 5,
            "verified": False,
        })
        db.save_diagnosis(diagnosis_id, row["inspection_id"], row["vehicle_id"], blocks)
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (row["vehicle_id"],))
    session = legacy.session_by_id(row["vehicle_id"], blocks.get("session_id", ""))
    workflow = legacy.workflow_for(vehicle, session) if vehicle and session else None
    return {"ok": True, "added": added, "blocks": blocks, "workflow": workflow}


# ------------------------------------------------------------------ documents / sources

@app.post("/api/vehicles/{vehicle_id}/documents")
async def upload_document(vehicle_id: str, file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(400, "пустой файл")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"файл больше {settings.max_upload_mb} МБ")
    try:
        result = legacy.add_vehicle_document(vehicle_id, file.filename or "document.txt", data)
    except ingest.IngestError as exc:
        raise HTTPException(400, str(exc))
    if result.get("error"):
        raise HTTPException(404, result["error"])
    return result


@app.delete("/api/vehicles/{vehicle_id}/documents/{doc_id}")
def delete_document(vehicle_id: str, doc_id: str) -> dict:
    result = legacy.delete_vehicle_document(vehicle_id, doc_id)
    if not result:
        raise HTTPException(404, "document not found")
    return result


@app.get("/api/vehicles/{vehicle_id}/diagnosis")
def latest_diagnosis(vehicle_id: str) -> dict:
    row = db.one("SELECT * FROM diagnoses WHERE vehicle_id=? ORDER BY updated_at DESC LIMIT 1", (vehicle_id,))
    if not row:
        raise HTTPException(404, "diagnosis not found")
    row["blocks"] = pipeline.enrich(_json_dict(row["blocks"]), vehicle_id)
    return {"diagnosis_id": row["id"], "vehicle_id": vehicle_id, "blocks": row["blocks"]}


@app.get("/api/documents")
def documents(scope: Optional[str] = None, vehicle_id: str = "") -> dict:
    items = legacy.documents_for(vehicle_id)
    if scope:
        items = [i for i in items if (i.get("scope") or "") == scope]
    return {"items": items}


def _source_content_allowed(request: Request) -> bool:
    """Текст и страницы руководств — только локально (по умолчанию).

    DOCUMENT_ORIGINALS=local — loopback, off — 404, all — явное разрешение.
    """
    policy = (os.getenv("DOCUMENT_ORIGINALS", "local") or "local").strip().lower()
    if policy == "off":
        return False
    if policy == "all":
        return True
    host = (request.client.host if request.client else "") or ""
    return host in {"127.0.0.1", "::1", "localhost", "testclient"}


def _require_source_content(request: Request) -> None:
    if not _source_content_allowed(request):
        raise HTTPException(404, "source not found")


@app.get("/api/sources/{source_id}/pages/{page}")
def source_page(source_id: str, page: int, request: Request) -> dict:
    _require_source_content(request)
    chunks = legacy.source_page(source_id, page)
    total = page_images.page_count(source_id)
    if total and not (1 <= page <= total):
        raise HTTPException(404, "page not found")
    has_images = page_images.pdf_path(source_id) is not None
    if not chunks and not has_images:
        raise HTTPException(404, "page not found")
    return {
        "source_id": source_id, "page": page, "chunks": chunks,
        "page_count": total, "text_available": bool(chunks),
        "image": ({"full": page_images.image_url(source_id, page, "full"),
                   "thumb": page_images.image_url(source_id, page, "thumb")}
                  if has_images else None),
    }


@app.get("/api/sources/{source_id}/pages/{page}/image")
def source_page_image(source_id: str, page: int, request: Request,
                      variant: str = "full"):
    _require_source_content(request)
    if variant not in page_images.VARIANTS:
        raise HTTPException(400, "variant должен быть full или thumb")
    path = page_images.render_page(source_id, page, variant)
    if not path:
        raise HTTPException(404, "page image not found")
    return FileResponse(
        path, media_type="image/webp",
        headers={
            # документы не публикуются: никаких общих кэшей и индексации
            "Cache-Control": "private, no-store",
            "X-Robots-Tag": "noindex, nofollow",
            "Content-Disposition": f'inline; filename="page-{page}.webp"',
        },
    )


# ------------------------------------------------------------------ requests / feedback

class RequestIn(BaseModel):
    diagnosis_id: str


@app.post("/api/requests")
def create_request(payload: RequestIn) -> dict:
    row = db.get_diagnosis(payload.diagnosis_id)
    if not row:
        raise HTTPException(404, "diagnosis not found")
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (row["vehicle_id"],)) or {"id": row["vehicle_id"]}
    body = legacy.request_payload_from_blocks(vehicle, row["blocks"])
    if not body.get("references"):
        raise HTTPException(409, "нет проверенных ссылок на руководство")
    rid = db.new_id("req")
    db.execute("INSERT INTO requests (id,vehicle_id,diagnosis_id,payload,status,created_at)"
               " VALUES (?,?,?,?,?,?)",
               (rid, row["vehicle_id"], payload.diagnosis_id,
                json.dumps(body, ensure_ascii=False), "draft", db.now()))
    return {"id": rid, "status": "draft", "payload": body}


@app.post("/api/requests/{request_id}/send")
def send_request(request_id: str) -> dict:
    row = db.one("SELECT * FROM requests WHERE id=?", (request_id,))
    if not row:
        raise HTTPException(404, "request not found")
    body = json.loads(row["payload"])
    try:
        result = v6.send_ticket(body)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"ТОиР недоступен: {exc}") from exc
    db.execute("UPDATE requests SET status='sent', sent_at=? WHERE id=?", (db.now(), request_id))
    db.execute("INSERT INTO tickets (id,ticket_id,vehicle_id,session_id,payload,created_at)"
               " VALUES (?,?,?,?,?,?)",
               (db.new_id("tkt"), result["ticket_id"], row["vehicle_id"],
                body.get("session_id", ""), row["payload"], db.now()))
    return {"id": request_id, "status": "sent", "system": "1С:ТОиР",
            "number": result["ticket_id"], "sent_at": db.now(),
            "simulated": False, "delivered": True}


@app.get("/api/requests")
def list_requests() -> dict:
    return {"items": db.rows("SELECT * FROM requests ORDER BY created_at DESC")}


class FeedbackIn(BaseModel):
    diagnosis_id: str = ""
    vehicle_id: str = "veh-001"
    confirmed: bool = True
    cause: str = ""
    work: str = ""
    minutes: int = 0
    comment: str = ""


@app.post("/api/feedback")
def feedback(payload: FeedbackIn) -> dict:
    fid = db.new_id("fb")
    body = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    db.execute("INSERT INTO feedback (id,vehicle_id,diagnosis_id,payload,created_at) VALUES (?,?,?,?,?)",
               (fid, body["vehicle_id"], body["diagnosis_id"], json.dumps(body, ensure_ascii=False), db.now()))
    return {"id": fid, "saved": True, "added_to_model_clone": bool(body.get("confirmed"))}


# ------------------------------------------------------------------ photo

@app.post("/api/photo")
async def photo(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(400, "пустой файл")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"файл больше {settings.max_upload_mb} МБ")
    content_type = (file.content_type or "").lower()
    if content_type and not content_type.startswith("image/") and content_type != "application/octet-stream":
        raise HTTPException(400, "ожидается изображение")
    description = vision.describe(data)
    if description:
        return {"ok": True, "source": "vision", "analyzed": True, "description": description}
    return {
        "ok": True,
        "source": "demo",
        "analyzed": False,
        "capability": "vision",
        "description": "Фото получено, но разбор не выполнялся: vision-модель в этом окружении "
                       "выключена (см. /api/capabilities). Снимок не анализировался.",
    }


# ------------------------------------------------------------------ chat

class ChatIn(BaseModel):
    vehicle_id: str = "veh-001"
    diagnosis_id: str = ""
    message: str = ""
    demo: bool = False


@app.get("/api/chat/{vehicle_id}")
def chat_history(vehicle_id: str) -> dict:
    return {"items": db.rows("SELECT role, text, created_at FROM messages WHERE vehicle_id=? ORDER BY created_at", (vehicle_id,))}


@app.post("/api/chat")
def chat(payload: ChatIn) -> dict:
    if not payload.message.strip():
        raise HTTPException(400, "пустое сообщение")
    db.execute("INSERT INTO messages (id,vehicle_id,role,text,created_at) VALUES (?,?,?,?,?)",
               (db.new_id("msg"), payload.vehicle_id, "user", payload.message.strip(), db.now()))
    result = legacy.chat_reply(payload.vehicle_id, payload.diagnosis_id, payload.message,
                               demo=payload.demo)
    answer = (result.get("reply") or {}).get("text", "")
    if answer:
        db.execute("INSERT INTO messages (id,vehicle_id,role,text,created_at) VALUES (?,?,?,?,?)",
                   (db.new_id("msg"), payload.vehicle_id, "agent", answer, db.now()))
    return result


# ------------------------------------------------------------------ demo

DEMO_FEATURES = {
    "vibration_mm_s": 7.8, "oil_pressure_kpa": 210,
    "compression_bar": [24.1, 23.8, 22.9, 24.0],
    "coolant_temp_c": 96, "noise_db": 88,
}


@app.get("/api/demo/scenarios")
def demo_scenarios() -> dict:
    return {"items": [
        {"id": "knock", "title": "Стук в двигателе", "seconds": 90,
         "text": "ML-ответ → объяснение → процедура со страницей → вопросы → заявка"},
        {"id": "new-vehicle", "title": "Новый автомобиль", "seconds": 60,
         "text": "клон марки и модели: что проверить сразу"},
        {"id": "photo", "title": "Фото детали", "seconds": 70,
         "text": "снимок генератора и шильдика → распознавание → каталог"},
    ]}


@app.post("/api/demo/run")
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


@app.get("/api/sources/{source_id}")
def source_outline(source_id: str, request: Request) -> dict:
    _require_source_content(request)
    # реальные руководства и документы машин — из индекса manuals.jsonl
    from app.rag.manuals import index as manual_index
    chunks = [c for c in manual_index.chunks if c["manual_id"] == source_id]
    if not chunks:
        chunks = [c for c in manual_index.chunks if c["manual"] == source_id]
    total_pages = page_images.page_count(source_id)
    has_images = page_images.pdf_path(source_id) is not None
    if chunks:
        seen, pages = set(), []
        for chunk in sorted(chunks, key=lambda c: c["pdf_page"]):
            if chunk["pdf_page"] in seen:
                continue
            seen.add(chunk["pdf_page"])
            raw = (chunk.get("text") or "").strip()
            raw = re.sub(r"^\s*(?:\d{1,4}|[IVXLC]{1,8})\s+", "", raw)
            raw = re.sub(r"^(?:Продолжение таблицы\s*\d*\s*)?(?:Причины неисправности\s*)?"
                         r"(?:Способ устранения\s*)?", "", raw).strip()
            section = raw[:90].strip() or chunk.get("title") or source_id
            pages.append({"page": chunk["pdf_page"], "section": section})
        return {"source_id": source_id, "title": chunks[0].get("title") or source_id,
                "pages": pages, "total": len(pages),
                "page_count": total_pages or max((p["page"] for p in pages), default=0),
                "text_pages": len(pages), "has_images": has_images}
    if has_images and total_pages:
        # скан без текстового слоя: текст пуст, но оригиналы страниц доступны
        row = db.one("SELECT title FROM documents WHERE source_id=?", (source_id,)) \
            or db.one("SELECT title FROM manuals WHERE id=?", (source_id,))
        return {"source_id": source_id, "title": (row or {}).get("title") or source_id,
                "pages": [], "total": 0, "page_count": total_pages,
                "text_pages": 0, "has_images": True}
    # старый демо-корпус: только для записанных примеров
    chunks = [c for c in pipeline.corpus().chunks if c["source_id"] == source_id]
    if not chunks:
        raise HTTPException(404, "source not found")
    chunks.sort(key=lambda c: c["pdf_page"])
    pages = [{"page": c["pdf_page"], "section": c["section"]} for c in chunks]
    title = chunks[0]["title"] if chunks else source_id
    return {"source_id": source_id, "title": title, "pages": pages, "total": len(pages),
            "page_count": total_pages or max((p["page"] for p in pages), default=0),
            "text_pages": len(pages), "has_images": has_images}


# ------------------------------------------------------------------ economics

@app.get("/api/economics")
def economics() -> dict:
    return telemetry.summary()


@app.get("/api/economics/calls")
def economics_calls(limit: int = 200) -> dict:
    # отрицательный limit раньше отрезал хвост истории, а не возвращал пусто/всё
    limit = min(max(limit, 1), 1000)
    return {"items": telemetry.calls(limit)}


@app.get("/api/economics/export.xlsx")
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


# ------------------------------------------------------------------ static / app

WEB = settings.root / "web"
DESIGN = settings.root / "design-preview"

if (WEB / "static").exists():
    app.mount("/static", StaticFiles(directory=str(WEB / "static")), name="static")


@app.get("/")
def index() -> RedirectResponse:
    return RedirectResponse("/app")


@app.get("/app")
def live_app() -> FileResponse:
    return FileResponse(WEB / "app.html")


@app.get("/v6")
def v6_app() -> RedirectResponse:
    return RedirectResponse("/app")


if DESIGN.exists():
    app.mount("/design", StaticFiles(directory=str(DESIGN), html=True), name="design")
