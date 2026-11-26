"""HTTP-маршруты приложения."""
from __future__ import annotations

import json
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agent import pipeline, v6
from app.api import legacy_adapter as legacy
from app.core.config import settings
from app.storage import db

router = APIRouter()


# ------------------------------------------------------------------ vehicles

@router.get("/api/vehicles")
def vehicles() -> dict:
    items = legacy.fleet_items()
    today = db.now()[:10]
    sent = db.one("SELECT COUNT(*) AS n FROM tickets WHERE created_at LIKE ?", (today + "%",)) or {"n": 0}
    def needs_attention(item: dict) -> bool:
        last = item.get("last_diagnosis") or {}
        return last.get("risk") in ("high", "medium") or last.get("status") == "check_failed"

    return {"items": items, "total": len(items), "sent_today": sent["n"],
            "attention": sum(1 for i in items if needs_attention(i))}


@router.get("/api/vehicles/{vehicle_id}")
def vehicle(vehicle_id: str) -> dict:
    payload = legacy.vehicle_payload(vehicle_id)
    if not payload:
        raise HTTPException(404, "vehicle not found")
    return payload


@router.post("/api/vehicles")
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


@router.post("/api/inspections")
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


@router.post("/api/inspections/run")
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
        except Exception as exc:  # сбой ML/индекса не должен врать вердиктом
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


@router.post("/api/vehicles/{vehicle_id}/inspection-requests")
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


@router.get("/api/diagnosis/{diagnosis_id}")
def get_diagnosis(diagnosis_id: str) -> dict:
    row = db.get_diagnosis(diagnosis_id)
    if not row:
        raise HTTPException(404, "diagnosis not found")
    return {"diagnosis_id": diagnosis_id, "vehicle_id": row["vehicle_id"],
            "blocks": pipeline.enrich(row["blocks"], row["vehicle_id"])}


class AnswersIn(BaseModel):
    answers: dict = {}


@router.post("/api/diagnosis/{diagnosis_id}/answers")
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


@router.post("/api/diagnosis/{diagnosis_id}/checks")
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


@router.post("/api/diagnosis/{diagnosis_id}/checks/add")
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



# ------------------------------------------------------------------ requests / feedback

class RequestIn(BaseModel):
    diagnosis_id: str


@router.post("/api/requests")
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


@router.post("/api/requests/{request_id}/send")
def send_request(request_id: str) -> dict:
    row = db.one("SELECT * FROM requests WHERE id=?", (request_id,))
    if not row:
        raise HTTPException(404, "request not found")
    body = json.loads(row["payload"])
    try:
        result = v6.send_ticket(body)
    except Exception as exc:  # внешний сбой превращаем в понятный HTTP-ответ
        raise HTTPException(502, f"ТОиР недоступен: {exc}") from exc
    db.execute("UPDATE requests SET status='sent', sent_at=? WHERE id=?", (db.now(), request_id))
    db.execute("INSERT INTO tickets (id,ticket_id,vehicle_id,session_id,payload,created_at)"
               " VALUES (?,?,?,?,?,?)",
               (db.new_id("tkt"), result["ticket_id"], row["vehicle_id"],
                body.get("session_id", ""), row["payload"], db.now()))
    return {"id": request_id, "status": "sent", "system": "1С:ТОиР",
            "number": result["ticket_id"], "sent_at": db.now(),
            "simulated": False, "delivered": True}


@router.get("/api/requests")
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


@router.post("/api/feedback")
def feedback(payload: FeedbackIn) -> dict:
    fid = db.new_id("fb")
    body = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    db.execute("INSERT INTO feedback (id,vehicle_id,diagnosis_id,payload,created_at) VALUES (?,?,?,?,?)",
               (fid, body["vehicle_id"], body["diagnosis_id"], json.dumps(body, ensure_ascii=False), db.now()))
    return {"id": fid, "saved": True, "added_to_model_clone": bool(body.get("confirmed"))}
