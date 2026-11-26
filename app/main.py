"""HTTP API «Цифрового механика»."""
from __future__ import annotations

from typing import Optional

import json

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.agent import orchestrator, pipeline, v6
from app.api import ingest
from mocks import ml as mock_ml, toir as mock_toir
from app.llm import vision
from app.core import telemetry
from app.core.capabilities import capabilities
from app.core.config import settings
from app.storage import db

app = FastAPI(title="Цифровой механик", version="0.1.0")
app.include_router(mock_ml.router)
app.include_router(mock_toir.router)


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
    return {"status": "ok", "mode": settings.mode, "llm": settings.llm_enabled}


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
    verdict = v6.build_verdict(vehicle, session)
    if not verdict.get("request_allowed"):
        raise HTTPException(409, "для этого статуса заявка не формируется")
    body = v6.ticket_payload(vehicle, session, verdict, payload.conclusion)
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
    rows = db.rows("SELECT * FROM vehicles")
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
    return {"stats": manual_index.stats(),
            "manuals": db.rows("SELECT * FROM manuals ORDER BY title")}


@app.get("/api/v6/page/{manual_id}/{page}")
def v6_page(manual_id: str, page: int) -> dict:
    from app.rag.manuals import index as manual_index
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
    items = db.rows("SELECT * FROM vehicles ORDER BY name")
    for item in items:
        diag = db.one("SELECT id, blocks, updated_at FROM diagnoses WHERE vehicle_id=? ORDER BY updated_at DESC LIMIT 1", (item["id"],))
        item["last_diagnosis"] = None
        if diag:
            blocks = _json_dict(diag["blocks"])
            diag_block = blocks.get("diagnosis")
            if not isinstance(diag_block, dict):
                diag_block = {}
            item["last_diagnosis"] = {
                "id": diag["id"],
                "lead": diag_block.get("lead", ""),
                "risk": diag_block.get("risk", ""),
                "updated_at": diag["updated_at"],
            }
    today = db.now()[:10]
    sent_today = db.one("SELECT COUNT(*) AS n FROM requests WHERE sent_at LIKE ?", (today + "%",)) or {"n": 0}
    return {"items": items, "total": len(items),
            "sent_today": sent_today["n"],
            "attention": sum(1 for i in items if (i.get("last_diagnosis") or {}).get("risk") in ("high", "medium"))}


@app.get("/api/vehicles/{vehicle_id}")
def vehicle(vehicle_id: str) -> dict:
    item = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))
    if not item:
        raise HTTPException(404, "vehicle not found")
    item["documents"] = db.rows("SELECT * FROM documents WHERE vehicle_id=? OR vehicle_id=''", (vehicle_id,))
    item["history"] = db.rows(
        "SELECT * FROM history WHERE vehicle_id=?"
        " ORDER BY substr(date,7,4)||substr(date,4,2)||substr(date,1,2) DESC",
        (vehicle_id,),
    )
    return item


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
    vehicle_id: str = "veh-001"
    features: dict = {}


@app.post("/api/inspections")
def create_inspection(payload: InspectionIn) -> dict:
    payload_dict = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    inspection_id = db.new_id("insp")
    db.execute("INSERT INTO inspections (id,vehicle_id,payload,created_at) VALUES (?,?,?,?)",
               (inspection_id, payload_dict["vehicle_id"], json.dumps(payload_dict), db.now()))
    blocks = pipeline.build_blocks(payload_dict)
    diagnosis_id = db.new_id("diag")
    db.save_diagnosis(diagnosis_id, inspection_id, payload_dict["vehicle_id"], blocks)
    return {"diagnosis_id": diagnosis_id, "inspection_id": inspection_id, "blocks": blocks}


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
            updated = True
    if not updated:
        raise HTTPException(404, "checklist item not found")
    db.save_diagnosis(diagnosis_id, row["inspection_id"], row["vehicle_id"], blocks)
    return {"ok": True, "diagnosis_id": diagnosis_id, "action": payload.action, "done": payload.done}


# ------------------------------------------------------------------ documents / sources

@app.post("/api/vehicles/{vehicle_id}/documents")
async def upload_document(vehicle_id: str, file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(400, "пустой файл")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"файл больше {settings.max_upload_mb} МБ")
    try:
        result = ingest.add_document(vehicle_id, file.filename or "document.txt", data)
    except ingest.IngestError as exc:
        raise HTTPException(400, str(exc))
    return result


@app.get("/api/vehicles/{vehicle_id}/diagnosis")
def latest_diagnosis(vehicle_id: str) -> dict:
    row = db.one("SELECT * FROM diagnoses WHERE vehicle_id=? ORDER BY updated_at DESC LIMIT 1", (vehicle_id,))
    if not row:
        raise HTTPException(404, "diagnosis not found")
    row["blocks"] = pipeline.enrich(_json_dict(row["blocks"]), vehicle_id)
    return {"diagnosis_id": row["id"], "vehicle_id": vehicle_id, "blocks": row["blocks"]}


@app.get("/api/documents")
def documents(scope: Optional[str] = None) -> dict:
    if scope:
        items = db.rows("SELECT * FROM documents WHERE scope=?", (scope,))
    else:
        items = db.rows("SELECT * FROM documents")
    return {"items": items}


@app.get("/api/sources/{source_id}/pages/{page}")
def source_page(source_id: str, page: int) -> dict:
    chunks = [c for c in pipeline.corpus().chunks
              if c["source_id"] == source_id and c["pdf_page"] == page]
    if not chunks:
        raise HTTPException(404, "page not found")
    # служебные токены BM25 не должны уходить в API
    public = [{k: v for k, v in c.items() if not k.startswith("_")} for c in chunks]
    return {"source_id": source_id, "page": page, "chunks": public}


# ------------------------------------------------------------------ requests / feedback

class RequestIn(BaseModel):
    diagnosis_id: str


@app.post("/api/requests")
def create_request(payload: RequestIn) -> dict:
    row = db.get_diagnosis(payload.diagnosis_id)
    if not row:
        raise HTTPException(404, "diagnosis not found")
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (row["vehicle_id"],)) or {"id": row["vehicle_id"]}
    body = pipeline.request_payload(vehicle, row["blocks"])
    rid = db.new_id("req")
    db.execute("INSERT INTO requests (id,vehicle_id,diagnosis_id,payload,status,created_at) VALUES (?,?,?,?,?,?)",
               (rid, row["vehicle_id"], payload.diagnosis_id, json.dumps(body, ensure_ascii=False), "draft", db.now()))
    return {"id": rid, "status": "draft", "payload": body}


@app.post("/api/requests/{request_id}/send")
def send_request(request_id: str) -> dict:
    row = db.one("SELECT * FROM requests WHERE id=?", (request_id,))
    if not row:
        raise HTTPException(404, "request not found")
    db.execute("UPDATE requests SET status='sent', sent_at=? WHERE id=?", (db.now(), request_id))
    # Внешняя система не подключена: статус меняем локально, доставку не изображаем
    return {"id": request_id, "status": "sent", "system": "1С:ТОиР",
            "number": "ТОиР-" + request_id.split("-")[-1].upper(), "sent_at": db.now(),
            "delivered": False, "simulated": True,
            "note": "интеграция с 1С:ТОиР не подключена — заявка сохранена локально"}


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


@app.get("/api/chat/{vehicle_id}")
def chat_history(vehicle_id: str) -> dict:
    return {"items": db.rows("SELECT role, text, created_at FROM messages WHERE vehicle_id=? ORDER BY created_at", (vehicle_id,))}


@app.post("/api/chat")
def chat(payload: ChatIn) -> dict:
    if not payload.message.strip():
        raise HTTPException(400, "пустое сообщение")
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (payload.vehicle_id,)) or {"id": payload.vehicle_id}
    row = db.get_diagnosis(payload.diagnosis_id) if payload.diagnosis_id else None
    blocks = row["blocks"] if row else {}
    use_llm = settings.mode != "demo"
    reply = pipeline.chat_reply(vehicle, blocks, payload.message, use_llm=use_llm)
    mid = db.new_id("msg")
    db.execute("INSERT INTO messages (id,vehicle_id,role,text,created_at) VALUES (?,?,?,?,?)",
               (mid, payload.vehicle_id, "user", payload.message, db.now()))
    db.execute("INSERT INTO messages (id,vehicle_id,role,text,created_at) VALUES (?,?,?,?,?)",
               (db.new_id("msg"), payload.vehicle_id, "agent", reply["text"], db.now()))
    return {"reply": reply}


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
def demo_run(vehicle_id: str = "veh-001") -> dict:
    blocks = pipeline.build_blocks({"vehicle_id": vehicle_id, "features": DEMO_FEATURES}, use_llm=False)
    blocks["demo"] = True
    blocks["trace"].append({"stage": "DEMO", "detail": "ответ из подготовленного примера", "ms": 0})
    diagnosis_id = db.new_id("demo")
    db.save_diagnosis(diagnosis_id, "demo", vehicle_id, blocks)
    return {"diagnosis_id": diagnosis_id, "blocks": blocks}


@app.get("/api/sources/{source_id}")
def source_outline(source_id: str) -> dict:
    chunks = [c for c in pipeline.corpus().chunks if c["source_id"] == source_id]
    if not chunks:
        raise HTTPException(404, "source not found")
    chunks.sort(key=lambda c: c["pdf_page"])
    pages = [{"page": c["pdf_page"], "section": c["section"]} for c in chunks]
    title = chunks[0]["title"] if chunks else source_id
    return {"source_id": source_id, "title": title, "pages": pages, "total": len(pages)}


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
def v6_app() -> FileResponse:
    return FileResponse(WEB / "v6.html")


if DESIGN.exists():
    app.mount("/design", StaticFiles(directory=str(DESIGN), html=True), name="design")
