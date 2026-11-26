"""Смоук контура ТЗ v6: моки, три статуса, заявка, отказ, изоляция двигателей, импорт.

Запуск:  .venv/bin/python tests/smoke_v6.py

Живые вызовы LLM запрещены: ключ и адрес провайдера очищаются до импорта приложения,
а tool calling проверяется подменённым adapter.chat. Mock ML/ТОиР вызываются через
TestClient, без сети и без отдельного uvicorn.

Тест поднимает собственные временные DATA_DIR/LOG_DIR и наполняет их
scripts/seed.py + scripts.import_v6.py, поэтому боевая база не трогается.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import traceback
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="dm-smoke-v6-")
os.environ.update(
    MODE="demo",
    DATA_DIR=os.path.join(_TMP, "data"),
    LOG_DIR=os.path.join(_TMP, "logs"),
    LLM_BASE_URL="",
    LLM_API_KEY="",
    EMBED_PROVIDER="none",
    OCR_PROVIDER="none",
    VISION_PROVIDER="none",
    OLLAMA_BASE_URL="http://127.0.0.1:9",
    MAX_UPLOAD_MB="1",
    DAILY_TOKEN_CAP="0",
    MOCK_ML_URL="http://testserver/mock/ml",
    MOCK_TOIR_URL="http://testserver/mock/toir",
)

# Индекс руководств читается при импорте app.rag.manuals, поэтому копируем его заранее.
# В git его нет (текст руководств не публикуется): в чистом клоне тест честно
# пропускается, а не падает на отсутствующем файле.
_SOURCE_INDEX = ROOT / "data" / "knowledge" / "manuals.jsonl"
if not _SOURCE_INDEX.exists():
    print("smoke_v6: нет локального индекса руководств — нужны PDF и scripts.ingest_manuals")
    shutil.rmtree(_TMP, ignore_errors=True)
    raise SystemExit(0)
_KNOWLEDGE = pathlib.Path(os.environ["DATA_DIR"]) / "knowledge"
_KNOWLEDGE.mkdir(parents=True, exist_ok=True)
shutil.copy2(_SOURCE_INDEX, _KNOWLEDGE / "manuals.jsonl")

from fastapi.testclient import TestClient  # noqa: E402

from app.agent import orchestrator, v6  # noqa: E402
from app.core import telemetry  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.llm import vision  # noqa: E402
from app.main import app  # noqa: E402
from app.rag.manuals import index  # noqa: E402
from app.storage import db  # noqa: E402
from scripts import import_v6, ingest_manuals, seed  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)

ML_FIELDS = {"vehicle_id", "session_id", "status", "anomaly_type", "anomaly_title",
             "anomaly_score", "confidence", "signal_quality", "description", "model_version"}
TICKET_FIELDS = {"vehicle_id", "session_id", "anomaly_type", "conclusion", "urgency",
                 "operations", "spare_parts", "references"}
ALLOWED = {
    "ЯМЗ-236М2": {"236-3902150-Б РЭ", "236.01.01 РК"},
    "ЯМЗ-536": {"536.3902150 РЭ", "536.01.02 РК"},
    "ЗМЗ-5234.10": {"ЗМЗ-5234.10 РК"},
    "ЗМЗ-40904.10": {"ЗМЗ-40904/40905 РЭ"},
    "ЗМЗ-40905.10": {"ЗМЗ-40904/40905 РЭ"},
}
# Внутренние id руководств по двигателям: документы машины не должны выходить за свой набор.
ALLOWED_IDS = {
    "ЯМЗ-236М2": {"yamz236-rk", "yamz236-re"},
    "ЯМЗ-536": {"yamz536-rk", "yamz536-re"},
    "ЗМЗ-5234.10": {"zmz5234-rk"},
    "ЗМЗ-40904.10": {"zmz409-rk"},
    "ЗМЗ-40905.10": {"zmz409-rk"},
}
ANOMALY_TYPE = re.compile(r"^F(0[1-9]|1[0-4])$")


# ---------------------------------------------------------------- helpers

class _Resp:
    def __init__(self, response) -> None:
        self.status_code = response.status_code
        self.text = response.text
        self._response = response

    def json(self):
        return self._response.json()


class _Client:
    """httpx.Client, который ходит в приложение через TestClient, а не в сеть."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def post(self, url, json=None, **kwargs):
        path = url.split("testserver", 1)[-1]
        return _Resp(client.post(path, json=json))


def check(condition, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def ok(response, expected: int = 200, label: str = "") -> dict:
    check(response.status_code == expected,
          f"{label or response.request.url.path}: ждали {expected}, получили "
          f"{response.status_code}: {response.text[:300]}")
    try:
        return response.json()
    except ValueError:
        return {}


def sessions_with(status: str) -> list[dict]:
    return db.rows("SELECT * FROM sessions WHERE status=?", (status,))


def last_with(status: str) -> dict:
    row = db.one(
        "SELECT v.*, s.session_id AS session_id FROM vehicles v JOIN sessions s ON s.vehicle_id=v.id"
        " WHERE s.checked_at=(SELECT MAX(checked_at) FROM sessions WHERE vehicle_id=v.id)"
        " AND s.status=? ORDER BY v.id LIMIT 1", (status,))
    check(row is not None, f"в импорте нет машины с последним статусом {status}")
    return row


def vehicle_for(engine: str, status: str = "", exclude: str = "") -> dict:
    sql = ("SELECT v.* FROM vehicles v WHERE v.engine=?"
           + (" AND v.id<>?" if exclude else "")
           + " AND v.id IN (SELECT vehicle_id FROM sessions)")
    params = (engine, exclude) if exclude else (engine,)
    if status:
        sql += " AND v.id IN (SELECT vehicle_id FROM sessions WHERE status=?)"
        params = params + (status,)
    row = db.one(sql + " ORDER BY v.id LIMIT 1", params)
    check(row is not None, f"нет машины {engine} {status}")
    return row


def ticket_body(vehicle_id: str, session_id: str, anomaly_type: str = "F02") -> dict:
    return {
        "vehicle_id": vehicle_id,
        "session_id": session_id,
        "anomaly_type": anomaly_type,
        "conclusion": "Проверка по руководству",
        "urgency": "medium",
        "operations": ["Проверить натяжение ремня"],
        "spare_parts": [],
        "references": [{"manual": "236-3902150-Б РЭ", "pdf_page": 28}],
    }


# ---------------------------------------------------------------- 1. моки

def t_mock_ml_contract() -> None:
    health = ok(client.get("/mock/ml/health"), label="GET /mock/ml/health")
    check(health.get("vehicles") == 50 and health.get("sessions") == 195,
          f"mock ml: ожидалось 50/195, получили {health}")

    anomaly = sessions_with("anomaly")[0]
    body = ok(client.post("/mock/ml/diagnose", json={
        "vehicle_id": anomaly["vehicle_id"], "session_id": anomaly["session_id"]}),
        label="POST /mock/ml/diagnose")
    check(set(body) == ML_FIELDS, f"mock ml: поля ответа {sorted(body)} != {sorted(ML_FIELDS)}")
    check(body["status"] == anomaly["status"] == "anomaly", "mock ml: статус не anomaly")
    check(body["anomaly_type"] and ANOMALY_TYPE.match(body["anomaly_type"]),
          f"mock ml: тип {body['anomaly_type']} не F01–F14")
    check(body["signal_quality"] in ("good", "warning", "bad"), "mock ml: неизвестное качество сигнала")

    failed = sessions_with("check_failed")[0]
    body = ok(client.post("/mock/ml/diagnose", json={
        "vehicle_id": failed["vehicle_id"], "session_id": failed["session_id"]}),
        label="POST /mock/ml/diagnose (check_failed)")
    check(body["anomaly_type"] is None and body["anomaly_score"] is None,
          "mock ml: у check_failed должны быть пустые anomaly_*")
    check(body["signal_quality"] == "bad", "mock ml: у check_failed качество сигнала не bad")

    ok(client.post("/mock/ml/diagnose", json={"vehicle_id": "NOPE", "session_id": "S-0001"}),
       404, label="mock ml: неизвестная машина")
    ok(client.post("/mock/ml/diagnose", json={"vehicle_id": anomaly["vehicle_id"], "session_id": "S-9999"}),
       404, label="mock ml: неизвестная сессия")
    other = next(s for s in sessions_with("normal") if s["vehicle_id"] != anomaly["vehicle_id"])
    ok(client.post("/mock/ml/diagnose", json={
        "vehicle_id": anomaly["vehicle_id"], "session_id": other["session_id"]}),
       404, label="mock ml: чужая сессия")
    ok(client.post("/mock/ml/diagnose", json={"vehicle_id": "A"}),
       422, label="mock ml: неполный запрос")


def t_mock_toir_contract() -> None:
    anomaly = sessions_with("anomaly")[0]
    body = ticket_body(anomaly["vehicle_id"], anomaly["session_id"], anomaly["anomaly_type"])
    created = ok(client.post("/mock/toir/tickets", json=body), 201, label="POST /mock/toir/tickets")
    check(created.get("status") == "created", f"mock toir: статус {created}")
    check(re.match(r"^TKT-\d{4}$", created.get("ticket_id", "")),
          f"mock toir: ticket_id {created.get('ticket_id')}")

    second = ok(client.post("/mock/toir/tickets", json={**body, "urgency": "high"}),
                201, label="POST /mock/toir/tickets (второй)")
    check(int(second["ticket_id"][4:]) == int(created["ticket_id"][4:]) + 1,
          "mock toir: нумерация заявок не последовательная")

    ok(client.post("/mock/toir/tickets", json={**body, "vehicle_id": "NOPE"}),
       404, label="mock toir: неизвестная машина")
    ok(client.post("/mock/toir/tickets", json={**body, "session_id": "S-9999"}),
       404, label="mock toir: неизвестная сессия")

    # Старый контракт: не 422, а 418 «чайник» с перечнем старых полей.
    legacy = {
        "vehicle_id": anomaly["vehicle_id"], "session_id": anomaly["session_id"],
        "fault_id": "F02", "diagnosis": "x", "priority": "high",
        "works": ["a"], "parts": [], "source_pages": [1],
    }
    response = client.post("/mock/toir/tickets", json=legacy)
    check(response.status_code == 418,
          f"mock toir: старые поля дали {response.status_code}, а не 418")
    data = response.json()
    check("чайник" in data.get("detail", ""), f"mock toir: 418 без пояснения: {data}")
    check({"fault_id", "diagnosis", "priority", "works", "parts", "source_pages"}
          <= set(data.get("legacy_fields", [])),
          f"mock toir: 418 не перечислил старые поля: {data}")

    nested = dict(body)
    nested["references"] = [{"document": "manual", "page": 28}]
    response = client.post("/mock/toir/tickets", json=nested)
    check(response.status_code == 418, "mock toir: старые поля ссылки не дали 418")
    check(set(response.json().get("legacy_fields", [])) == {"document", "page"},
          f"mock toir: вложенные старые поля не найдены: {response.text[:200]}")

    # Старое поле вместе со всеми новыми — всё равно 418: клиент ещё на старой схеме.
    mixed = client.post("/mock/toir/tickets", json={**body, "fault_id": "F02"})
    check(mixed.status_code == 418,
          f"mock toir: старые+новые поля дали {mixed.status_code}, а не 418")

    # 422 остаётся для новых полей, просто неверных.
    ok(client.post("/mock/toir/tickets", json={**body, "urgency": "urgent"}),
       422, label="mock toir: urgency вне контракта")
    ok(client.post("/mock/toir/tickets", json={**body, "anomaly_type": "F15"}),
       422, label="mock toir: F15 вне контракта")
    no_spare = dict(body)
    no_spare.pop("spare_parts")
    ok(client.post("/mock/toir/tickets", json=no_spare),
       422, label="mock toir: пропущено spare_parts")


# ---------------------------------------------------------------- 2. три статуса

def t_three_statuses() -> None:
    expected = {
        "normal": (False, "Норма"),
        "check_failed": (False, "Сбой проверки"),
        "anomaly": (True, None),
    }
    for status, (allowed, title) in expected.items():
        vehicle = last_with(status)
        verdict = ok(client.post("/api/v6/diagnose", json={
            "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"]}),
            label=f"POST /api/v6/diagnose ({status})")
        check(verdict["status"] == status, f"{status}: вердикт вернул {verdict['status']}")
        check(verdict["request_allowed"] is allowed,
              f"{status}: request_allowed={verdict['request_allowed']}, ждали {allowed}")
        check(verdict["ml"]["status"] == status, f"{status}: статус ML не совпал")
        if title:
            check(verdict["title"] == title, f"{status}: заголовок {verdict['title']}")
            check(not verdict["citations"] and not verdict["checks"],
                  f"{status}: у статуса без отклонения не должно быть цитат/проверок")
        else:
            check(verdict.get("risk") in ("low", "medium", "high"),
                  f"anomaly: риск {verdict.get('risk')}")
            check(bool(verdict["citations"]), "anomaly: нет цитат из руководства")
            check(bool(verdict["checks"]), "anomaly: нет списка проверок")
            check(verdict.get("engine"), "anomaly: не указан двигатель")


# ---------------------------------------------------------------- 3. заявка и 409

def t_ticket_409_and_anomaly() -> None:
    for status in ("normal", "check_failed"):
        vehicle = last_with(status)
        ok(client.post("/api/v6/tickets", json={
            "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"]}),
           409, label=f"POST /api/v6/tickets ({status})")

    vehicle = last_with("anomaly")
    data = ok(client.post("/api/v6/tickets", json={
        "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"],
        "conclusion": "Проверить по руководству"}), label="POST /api/v6/tickets (anomaly)")
    check(re.match(r"^TKT-\d{4}$", data.get("ticket_id", "")),
          f"заявка: ticket_id {data.get('ticket_id')}")
    payload = data["payload"]
    check(set(payload) == TICKET_FIELDS, f"заявка: поля {sorted(payload)} != {sorted(TICKET_FIELDS)}")
    check(payload["anomaly_type"] and ANOMALY_TYPE.match(payload["anomaly_type"]),
          "заявка: anomaly_type не F01–F14")
    check(payload["urgency"] in ("low", "medium", "high"), "заявка: urgency вне контракта")
    check(payload["operations"], "заявка: пустые работы")
    check(payload["references"], "заявка: нет ссылок на документацию")
    check(all({"manual", "pdf_page"} == set(ref) for ref in payload["references"]),
          f"заявка: формат ссылок {payload['references']}")
    check(db.one("SELECT ticket_id FROM tickets WHERE ticket_id=?", (data["ticket_id"],)) is not None,
          "заявка: ticket_id не сохранён в БД")

    # Без реальных цитат заявка не формируется: выдуманная «страница 1» хуже 409.
    original = v6.build_verdict
    v6.build_verdict = lambda vehicle, session: {
        "status": "anomaly", "risk": "medium", "ml": {"anomaly_type": "F02"},
        "title": "Отклонение", "summary": "x", "citations": [], "checks": [],
        "request_allowed": True,
    }
    try:
        ok(client.post("/api/v6/tickets", json={
            "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"]}),
            409, label="заявка без цитат")
    finally:
        v6.build_verdict = original

    # Старый путь: normal/check_failed не дают заявку (нет проверенных ссылок).
    for status in ("normal", "check_failed"):
        row = last_with(status)
        diagnosis = ok(client.post("/api/inspections", json={"vehicle_id": row["id"]}),
                       label=f"POST /api/inspections ({status})")
        ok(client.post("/api/requests", json={"diagnosis_id": diagnosis["diagnosis_id"]}),
           409, label=f"POST /api/requests ({status})")


# ---------------------------------------------------------------- 4. отказ вне базы

def t_refusal() -> None:
    vehicle = last_with("anomaly")
    for question in ("какая погода завтра в Москве?",
                     "сколько стоит билет на поезд?",
                     "кто президент Франции?",
                     "расскажи про курс биткоина"):
        answer = ok(client.post("/api/v6/ask", json={
            "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"],
            "message": question}), label=f"POST /api/v6/ask ({question[:20]})")
        check(answer.get("refused") is True, f"отказ: «{question}» не распознан как вне базы")
        check(answer.get("citations") == [], f"отказ: «{question}» вернул цитаты")
        check(not re.search(r"\d", answer.get("answer", "")),
              f"отказ: в ответе есть цифры: {answer.get('answer')}")

    in_base = ok(client.post("/api/v6/ask", json={
        "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"],
        "message": "давление масла"}), label="POST /api/v6/ask (в базе)")
    check(in_base.get("refused") is False, "вопрос по базе ошибочно отклонён")
    check(in_base.get("citations"), "вопрос по базе остался без источника")

    # Уточнение по открытой проверке остаётся в своём руководстве.
    follow = ok(client.post("/api/v6/ask", json={
        "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"],
        "message": "почему это опасно?"}), label="POST /api/v6/ask (уточнение)")
    check(follow.get("refused") is False, "уточнение по проверке ошибочно отклонено")
    check(follow.get("citations"), "уточнение осталось без источника")
    check({c["manual"] for c in follow["citations"]} <= ALLOWED[vehicle["engine"]],
          f"уточнение цитирует чужое руководство: {follow['citations']}")


# ---------------------------------------------------------------- 5. изоляция двигателей

def t_engine_isolation() -> None:
    checked = set()
    for row in db.rows("SELECT DISTINCT engine FROM vehicles WHERE id IN"
                       " (SELECT vehicle_id FROM sessions)"):
        engine = row["engine"]
        check(engine in ALLOWED, f"неизвестный двигатель {engine}")
        vehicle = db.one(
            "SELECT v.*, s.session_id AS session_id FROM vehicles v"
            " JOIN sessions s ON s.vehicle_id=v.id"
            " WHERE v.engine=? AND s.status='anomaly' ORDER BY v.id LIMIT 1", (engine,))
        check(vehicle is not None, f"{engine}: нет anomaly-сессии")
        verdict = ok(client.post("/api/v6/diagnose", json={
            "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"]}),
            label=f"diagnose ({engine})")
        manuals = {c["manual"] for c in verdict["citations"]}
        check(manuals and manuals <= ALLOWED[engine],
              f"{engine}: чужие руководства в цитатах: {manuals}")
        check(not any("536" in m and "236" in engine for m in manuals),
              f"{engine}: просочился ЯМЗ-536: {manuals}")

        answer = ok(client.post("/api/v6/ask", json={
            "vehicle_id": vehicle["id"], "session_id": vehicle["session_id"],
            "message": "проверить зазоры клапанов и давление масла"}),
            label=f"ask ({engine})")
        cites = {c["manual"] for c in answer.get("citations", [])}
        check(cites <= ALLOWED[engine], f"{engine}: чат цитирует чужие руководства: {cites}")
        checked.add(engine)
    check(checked == set(ALLOWED), f"проверены не все двигатели: {checked}")


# ---------------------------------------------------------------- 6. числа

def t_numbers_verified() -> None:
    check(v6._number_in_text("10", "100 кПа") is False,
          "числа: 10 засчитано как найденное внутри 100")
    check(v6._number_in_text("2,9", "2.9 л") is True, "числа: запятая и точка не нормализованы")
    check(v6._number_in_text("0,5", "не более 0,5 мм") is True, "числа: 0,5 не найдено")
    check(v6._number_in_text("58", "температура 58 ºС") is True, "числа: 58 не найдено")

    numeric = numberless = 0
    for session in sessions_with("anomaly"):
        vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (session["vehicle_id"],))
        verdict = ok(client.post("/api/v6/diagnose", json={
            "vehicle_id": vehicle["id"], "session_id": session["session_id"]}),
            label="diagnose (числа)")
        for item in verdict["checks"]:
            pages = index.page(next((c["manual_id"] for c in index.chunks
                                     if c["manual"] == item["manual"]), ""), item["page"])
            text = " ".join(p["text"] for p in pages)
            numbers = item["numbers"]
            expected = (all(v6._number_in_text(n, text) for n in numbers)
                        if numbers else None)
            check(item["numbers_verified"] == expected,
                  f"числа: {item['manual']} стр. {item['page']} {numbers}: "
                  f"флаг {item['numbers_verified']}, по странице {expected}")
            if numbers:
                numeric += 1
                check(item["numbers_verified"] is True,
                      f"числа: {numbers} не найдены на своей странице {item['page']}")
            else:
                numberless += 1
                check(item["numbers_verified"] is None,
                      "числа: текст без чисел помечен как «сверено»")
    check(numeric > 0 and numberless > 0,
          f"числа: не проверены оба пути (с числами {numeric}, без {numberless})")


# ---------------------------------------------------------------- 7. страница, сводка, парк

def t_page_summary_fleet() -> None:
    page = ok(client.get("/api/v6/page/yamz236-rk/47"), label="GET /api/v6/page/yamz236-rk/47")
    check(page["page"] == 47 and page["chunks"], "страница: пустой ответ")
    check(all(c["manual_id"] == "yamz236-rk" for c in page["chunks"]),
          "страница: чужие чанки")
    by_name = ok(client.get("/api/v6/page/236.01.01 РК/47"), label="GET страницы по обозначению")
    check(by_name["chunks"], "страница: обозначение документа не разрешилось")
    # обозначение ЗМЗ-40904/40905 содержит «/» — UI кодирует его через encodeURIComponent
    slash = ok(client.get("/api/v6/page/%D0%97%D0%9C%D0%97-40904%2F40905%20%D0%A0%D0%AD/107"),
               label="GET страницы ЗМЗ-40904/40905")
    check(slash["chunks"] and slash["manual_id"] == "ЗМЗ-40904/40905 РЭ",
          f"страница: обозначение со слэшем не открылось: {slash.get('manual_id')}")
    ok(client.get("/api/v6/page/yamz236-rk/9999"), 404, label="GET пустой страницы")

    manuals = ok(client.get("/api/v6/manuals"), label="GET /api/v6/manuals")
    check(manuals["stats"]["manuals"] == 6 and 3000 <= manuals["stats"]["chunks"] <= 3200,
          f"руководства: {manuals['stats']}")
    check(len(manuals["manuals"]) == 6, "руководства: в БД не 6 записей")

    summary = ok(client.get("/api/v6/summary"), label="GET /api/v6/summary")
    counts = summary["counts"]
    check(sum(counts.values()) == 50, f"сводка: сумма статусов {counts} != 50")
    check(counts["no_session"] == 0, f"сводка: старые ТС попали в no_session: {counts}")
    check(counts["normal"] == 25 and counts["anomaly"] == 23 and counts["check_failed"] == 2,
          f"сводка: распределение последних проверок {counts}")
    check(all(item["type"] for item in summary["priority"]), "сводка: приоритет без типа")
    check(isinstance(summary["tickets"], int) and summary["tickets"] >= 1,
          "сводка: счётчик заявок")

    fleet = ok(client.get("/api/v6/vehicles"), label="GET /api/v6/vehicles")
    check(fleet["total"] == 50, f"парк: {fleet['total']} машин вместо 50")
    check(all(item["last_session"]["status"] for item in fleet["items"]),
          "парк: машина без последней проверки")
    only_normal = ok(client.get("/api/v6/vehicles", params={"status": "normal"}),
                     label="GET /api/v6/vehicles?status=normal")
    check(all(i["last_session"]["status"] == "normal" for i in only_normal["items"]),
          "парк: фильтр по статусу не работает")
    searched = ok(client.get("/api/v6/vehicles", params={"query": "ЯМЗ-536"}),
                  label="GET /api/v6/vehicles?query=")
    check(searched["items"] and all(i["engine"] == "ЯМЗ-536" for i in searched["items"]),
          "парк: поиск по двигателю не работает")


# ---------------------------------------------------------------- 8. импорт

def t_checklist_quality() -> None:
    """Для генератора в чек-лист попадает диагностика, а не монтаж."""
    session = db.one("SELECT * FROM sessions WHERE anomaly_type='F05' AND status='anomaly' LIMIT 1")
    check(session, "нет ни одной сессии F05 для проверки качества чек-листа")
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (session["vehicle_id"],))
    verdict = v6.build_verdict(vehicle, session)
    checks = verdict["checks"]
    check(len(checks) >= 1, "F05: чек-лист пуст")
    low = " ".join(c["text"].lower() for c in checks)
    check("установк" not in low, f"F05: в проверки попал монтаж: {[c['text'][:60] for c in checks]}")
    check(any(word in low for word in ("провер", "натяж", "креплен", "цеп")),
          f"F05: нет диагностических действий: {[c['text'][:60] for c in checks]}")


def t_check_feedback() -> None:
    """Результат мастера по пункту сохраняется вместе с комментарием."""
    session = db.one("SELECT * FROM sessions WHERE status='anomaly' AND anomaly_type='F01' LIMIT 1")
    check(session, "нет сессии F01 для проверки результата")
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (session["vehicle_id"],))
    diag = ok(client.post("/api/inspections", json={"vehicle_id": vehicle["id"]}),
              label="POST /api/inspections для результата проверки")
    check(diag["blocks"].get("checklist"), "F01: чек-лист пуст, результат сохранять некуда")
    action = diag["blocks"]["checklist"][0]["action"]
    saved = ok(client.post(f"/api/diagnosis/{diag['diagnosis_id']}/checks", json={
        "action": action, "done": True, "result": "issue",
        "comment": "Подтёк по хомуту, нужна замена"}), label="POST результата проверки")
    check(saved.get("result") == "issue", f"результат не сохранён: {saved}")
    again = ok(client.get(f"/api/diagnosis/{diag['diagnosis_id']}"), label="GET диагноза после результата")
    item = next(i for i in again["blocks"]["checklist"] if i["action"] == action)
    check(item.get("comment") == "Подтёк по хомуту, нужна замена", "комментарий мастера потерян")
    check(item.get("result") == "issue" and item.get("author") == "Мастер",
          f"результат/автор не сохранены: {item}")
    check(item.get("reported_at"), "время результата не зафиксировано")


def t_risk_rules() -> None:
    """Оценка, уверенность и риск считаются одинаково для всех проверок парка."""
    rows = db.rows("SELECT * FROM sessions WHERE status='anomaly'")
    check(len(rows) >= 60, f"риск: отклонений {len(rows)}, ожидалось не меньше 60")
    for row in rows:
        score = row.get("anomaly_score") or 0
        confidence = row.get("confidence") or 0
        expected = "high" if score >= 0.7 and confidence >= 0.7 else (
            "medium" if score >= 0.5 else "low")
        actual = v6.risk_of(row)
        check(actual == expected,
              f"риск: {row['session_id']} score={score} conf={confidence} -> {actual}, ждали {expected}")
        check(re.fullmatch(r"F(?:0[1-9]|1[0-4])", row.get("anomaly_type") or ""),
              f"риск: {row['session_id']} неизвестный тип {row.get('anomaly_type')}")
        check(row.get("anomaly_title"), f"риск: {row['session_id']} без названия отклонения")


def t_import_idempotent() -> None:
    import_v6.main()
    import_v6.main()
    check(db.one("SELECT COUNT(*) AS n FROM sessions")["n"] == 195,
          "импорт: повторный запуск изменил число проверок")
    check(db.one("SELECT COUNT(DISTINCT vehicle_id) AS n FROM sessions")["n"] == 50,
          "импорт: не 50 машин")
    empty = db.rows("SELECT * FROM vehicles WHERE (model='' OR model IS NULL)"
                    " AND id IN (SELECT DISTINCT vehicle_id FROM sessions)")
    check(empty, "импорт: не найдено ни одной машины без model — проверка не выполнилась")
    for row in empty:
        check(row["name"] and "None" not in row["name"],
              f"импорт: пустая model сломала имя: {row['name']!r}")
        check(row["name"] == row["make"], f"импорт: имя {row['name']!r} != make {row['make']!r}")


# ---------------------------------------------------------------- 9. оркестратор

def t_orchestrator() -> None:
    anomaly = last_with("anomaly")
    vehicle_id, session_id = anomaly["id"], anomaly["session_id"]

    ticket = ok(client.post("/api/v6/agent", json={
        "vehicle_id": vehicle_id, "session_id": session_id,
        "message": "создай заявку на дефектовку", "demo": True}),
        label="agent: заявка")
    check(ticket.get("ticket_id"), f"agent: заявка не создана: {ticket}")
    check(any(t["tool"] == "create_ticket" for t in ticket["tools"]),
          f"agent: create_ticket не залогирован: {ticket['tools']}")

    history = ok(client.post("/api/v6/agent", json={
        "vehicle_id": vehicle_id, "session_id": session_id,
        "message": "какая история проверок?", "demo": True}), label="agent: история")
    check(history["tools"] and history["tools"][0]["tool"] == "get_vehicle_history",
          f"agent: get_vehicle_history не залогирован: {history.get('tools')}")

    rag = ok(client.post("/api/v6/agent", json={
        "vehicle_id": vehicle_id, "session_id": session_id,
        "message": "что проверить по давлению масла?", "demo": True}), label="agent: RAG")
    check(rag.get("refused") is False and rag.get("citations"),
          f"agent: RAG не ответил: {rag}")
    check(any(t["tool"] == "search_manuals" for t in rag["tools"]),
          f"agent: search_manuals не залогирован: {rag['tools']}")

    normal = last_with("normal")
    refused = ok(client.post("/api/v6/agent", json={
        "vehicle_id": normal["id"], "session_id": normal["session_id"],
        "message": "создай заявку", "demo": True}), label="agent: заявка по normal")
    check(refused.get("refused") is True, "agent: normal не отказал в заявке")
    check(any(t["tool"] == "create_ticket" for t in refused["tools"]),
          "agent: отказ инструмента не залогирован")

    # ML недоступен: инструмент возвращает ошибку, HTTP остаётся 200, а не 500.
    original_call_ml = v6.call_ml

    def broken_ml(*args, **kwargs):
        raise RuntimeError("ML down")

    try:
        v6.call_ml = broken_ml
        response = client.post("/api/v6/agent", json={
            "vehicle_id": vehicle_id, "session_id": session_id,
            "message": "создай заявку", "demo": True})
        check(response.status_code == 200,
              f"agent: падение ML дало {response.status_code}, а не 200")
        check(response.json().get("refused") is True, "agent: при падении ML нет отказа")
        ok(client.post("/api/v6/tickets", json={
            "vehicle_id": vehicle_id, "session_id": session_id}),
           502, label="заявка при недоступном ML")
    finally:
        v6.call_ml = original_call_ml

    # LLM-путь: tool calling без сети, через подменённый adapter.chat.
    original_chat = orchestrator.adapter.chat
    backup = (settings.llm_base_url, settings.llm_api_key, settings.mode)
    calls: list[dict] = []

    def fake_chat(messages, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {"choices": [{"message": {"content": "", "tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": "search_manuals",
                             # модель просит чужой двигатель — оркестратор обязан вернуть свой
                             "arguments": json.dumps({"engine_model": "ЯМЗ-536",
                                                      "query": "давление масла"})}}]}}]}
        return {"choices": [{"message": {"content": "Ответ по руководству"}}]}

    try:
        settings.llm_base_url, settings.llm_api_key, settings.mode = "http://fake", "test", "local"
        orchestrator.adapter.chat = fake_chat
        result = orchestrator.run("что с давлением масла?", vehicle_id, session_id, use_llm=True)
        check(result.get("answer") == "Ответ по руководству", f"LLM: ответ {result.get('answer')}")
        check(result["tools"] and result["tools"][0]["tool"] == "search_manuals",
              f"LLM: tool call не залогирован: {result.get('tools')}")
        check(result["tools"][0]["args"]["engine_model"] == anomaly["engine"],
              f"LLM: инструмент ушёл на чужой двигатель: {result['tools'][0]['args']}")
        check(all(c["manual"] in ALLOWED[anomaly["engine"]] for c in result["citations"]),
              f"LLM: цитаты чужого двигателя: {result['citations']}")
        check(len(calls) == 2, f"LLM: ожидалось 2 шага tool calling, было {len(calls)}")

        def broken_chat(messages, **kwargs):
            raise RuntimeError("LLM down")

        orchestrator.adapter.chat = broken_chat
        fallback = orchestrator.run("давление масла", vehicle_id, session_id, use_llm=True)
        check(fallback.get("answer"), "LLM: ошибка не привела к детерминированному ответу")
        check("llm_error" in fallback, "LLM: ошибка не помечена в ответе")
    finally:
        orchestrator.adapter.chat = original_chat
        settings.llm_base_url, settings.llm_api_key, settings.mode = backup


# ---------------------------------------------------------------- 9b. запуск проверки

def t_run_inspection() -> None:
    vehicle = last_with("anomaly")
    url = "/api/inspections/run"
    body = {"vehicle_id": vehicle["id"], "demo": True}

    first = ok(client.post(url, json=body), label="POST /api/inspections/run (создание)")
    check(first["blocks"]["session_id"] == vehicle["session_id"],
          "run: заключение собрано не по последней записи")
    check(first["reused"] is False and first["updated"] is False,
          f"run: первый запуск помечен reused={first['reused']} updated={first['updated']}")
    check(first["checks"] == len(first["blocks"].get("checklist") or []),
          "run: счётчик проверок расходится с чек-листом")

    again = ok(client.post(url, json=body), label="POST /api/inspections/run (повтор)")
    check(again["reused"] is True, "run: повторный запуск не переиспользовал заключение")
    check(again["diagnosis_id"] == first["diagnosis_id"],
          "run: повторный запуск создал второй диагноз")

    forced = ok(client.post(url, json={**body, "force": True}),
                label="POST /api/inspections/run (пересборка)")
    check(forced["reused"] is False and forced["updated"] is True,
          f"run: пересборка помечена reused={forced['reused']} updated={forced['updated']}")
    check(forced["diagnosis_id"] == first["diagnosis_id"],
          "run: пересборка создала дубль диагноза")
    check(db.one("SELECT COUNT(*) AS n FROM diagnoses WHERE vehicle_id=?", (vehicle["id"],))["n"] == 1,
          "run: у машины больше одного диагноза на запись")

    runs = db.rows("SELECT outcome FROM inspection_runs WHERE vehicle_id=? ORDER BY created_at",
                   (vehicle["id"],))
    check([r["outcome"] for r in runs] == ["created", "reused", "updated"],
          f"run: журнал запусков {[r['outcome'] for r in runs]}")


def t_inspection_request_without_ml() -> None:
    vid = "no-ml-test"
    db.save_vehicle({"id": vid, "name": "Машина без ML", "plate": "Т001ТТ01",
                     "engine": "ЗМЗ-40905.10"})
    response = client.post("/api/inspections/run", json={"vehicle_id": vid, "demo": True})
    check(response.status_code == 409, f"run без ML: {response.status_code}, а не 409")
    detail = response.json().get("detail") or {}
    check(detail.get("code") == "no_session", f"run без ML: код {detail.get('code')}")
    check(not response.json().get("blocks"), "run без ML: вернул заключение без записи")

    created = ok(client.post(f"/api/vehicles/{vid}/inspection-requests"),
                 label="POST /api/vehicles/{id}/inspection-requests")
    check(created["created"] is True and created["status"] == "pending",
          f"запрос проверки: {created}")
    repeat = ok(client.post(f"/api/vehicles/{vid}/inspection-requests"),
                label="повторный запрос проверки")
    check(repeat["created"] is False and repeat["request_id"] == created["request_id"],
          "запрос проверки не идемпотентен")

    card = ok(client.get(f"/api/vehicles/{vid}"), label="GET /api/vehicles/{id}")
    check((card.get("inspection_request") or {}).get("status") == "pending",
          "в карточке машины нет ожидающего запроса проверки")
    fleet = ok(client.get("/api/vehicles"), label="GET /api/vehicles (парк)")
    item = next((v for v in fleet["items"] if v["id"] == vid), {})
    check((item.get("inspection_request") or {}).get("status") == "pending",
          "в строке парка нет ожидающего запроса проверки")
    check(db.rows("SELECT * FROM inspection_runs WHERE vehicle_id=? AND outcome='no_session'", (vid,)),
          "отказ без записи ML не попал в журнал")


# ---------------------------------------------------------------- 9c. цепочка этапов

def _workflow(vid: str) -> dict:
    return ok(client.get(f"/api/vehicles/{vid}"), label="GET /api/vehicles/{id}")["workflow"]


def _step(workflow: dict, step_id: str) -> dict:
    return next((s for s in workflow["steps"] if s["id"] == step_id), {})


def t_workflow_chain() -> None:
    vehicle = db.one("SELECT * FROM vehicles WHERE id='A001MC178'")
    check(vehicle is not None, "в импорте нет A001MC178 для проверки цепочки")
    run = ok(client.post("/api/inspections/run",
                         json={"vehicle_id": vehicle["id"], "demo": True}),
             label="run для цепочки")
    diag = run["diagnosis_id"]
    checklist = run["blocks"].get("checklist") or []
    check(checklist, "у A001MC178 нет чек-листа — цепочку не проверить")

    wf = _workflow(vehicle["id"])
    check(wf["current"] == "checks", f"цепочка: текущий шаг {wf['current']}, а не checks")
    check(_step(wf, "checks")["state"] == "active", "цепочка: проверки не активны")
    check(_step(wf, "request")["state"] == "locked",
          "цепочка: заявка доступна до завершения проверок")
    check(_step(wf, "feedback")["state"] == "locked",
          "цепочка: отзыв доступен до заявки")
    check(_step(wf, "clarify").get("optional") is True,
          "цепочка: уточнения должны быть необязательными")

    added = ok(client.post(f"/api/diagnosis/{diag}/checks/add", json={
        "action": "Проверить натяжение ремня", "page": 10, "source_id": "zmz409-rk"}),
        label="добавление пункта в чек-лист")
    check(added["added"] is True, "добавленный пункт не сохранился")
    checklist = added["blocks"]["checklist"]
    check(_step(added["workflow"], "checks")["total"] == len(checklist),
          "добавленный пункт не попал в состояние цепочки")
    dup = ok(client.post(f"/api/diagnosis/{diag}/checks/add", json={
        "action": "Проверить натяжение ремня", "page": 10}),
        label="повторное добавление пункта")
    check(dup["added"] is False, "повторное добавление создало дубль")
    check(_step(dup["workflow"], "checks")["state"] == "active",
          "добавленный пункт не удержал шаг проверок активным")

    last = None
    for item in checklist:
        last = ok(client.post(f"/api/diagnosis/{diag}/checks", json={
            "action": item["action"], "done": False, "result": "help",
            "comment": "нужна помощь"}), label="отметка проверки")
    wf = last.get("workflow") if isinstance(last, dict) else None
    check(wf, "отметка проверки не вернула состояние цепочки")
    check(_step(wf, "checks")["state"] == "done",
          "цепочка: результат «нужна помощь» не завершает проверки")
    check(wf["current"] == "request", f"цепочка: после проверок шаг {wf['current']}")
    check(_step(wf, "request")["state"] == "active",
          "цепочка: заявка не стала активной после проверок")

    request = ok(client.post("/api/requests", json={"diagnosis_id": diag}),
                 label="создание заявки в цепочке")
    ok(client.post(f"/api/requests/{request['id']}/send"), label="отправка заявки")
    wf = _workflow(vehicle["id"])
    check(_step(wf, "request")["state"] == "done", "цепочка: заявка не закрылась")
    check(wf["current"] == "feedback", f"цепочка: после заявки шаг {wf['current']}")
    check(_step(wf, "feedback")["state"] == "active", "цепочка: отзыв не активировался")

    ok(client.post("/api/feedback", json={
        "vehicle_id": vehicle["id"], "diagnosis_id": diag,
        "confirmed": True, "cause": "yes", "work": "проверено", "minutes": 10}),
        label="отзыв в цепочке")
    wf = _workflow(vehicle["id"])
    check(wf["current"] == "done", f"цепочка: после отзыва шаг {wf['current']}")
    check(_step(wf, "feedback")["state"] == "done", "цепочка: отзыв не закрылся")
    check(wf["completed"] == wf["required"] == 3,
          f"цепочка: завершено {wf['completed']} из {wf['required']}")
    check(_step(wf, "clarify").get("optional") is True,
          "цепочка: уточнения стали обязательными")


def t_workflow_without_session() -> None:
    vid = "no-ml-workflow"
    db.save_vehicle({"id": vid, "name": "Без записи", "plate": "Т002ТТ02",
                     "engine": "ЗМЗ-40905.10"})
    wf = _workflow(vid)
    check(wf["current"] == "none" and not wf["steps"],
          f"цепочка без записи ML: {wf}")


# ---------------------------------------------------------------- 9d. оригиналы страниц

def t_page_images() -> None:
    from app.rag import page_images

    source = "yamz536-re"
    if not page_images.pdf_path(source):
        print("  (пропуск: PDF руководства недоступен локально)")
        return
    outline = ok(client.get(f"/api/sources/{source}"), label="GET /api/sources/{id}")
    check(outline["page_count"] == 285,
          f"reader: страниц PDF {outline['page_count']}, а не 285")
    check(outline["has_images"] is True, "reader: PDF найден, но has_images=false")

    image = client.get(f"/api/sources/{source}/pages/281/image")
    check(image.status_code == 200, f"страница 281: {image.status_code}")
    check(image.headers.get("content-type", "").startswith("image/webp"),
          f"страница 281: тип {image.headers.get('content-type')}")
    check(len(image.content) > 5000, "страница 281: подозрительно маленькая картинка")
    check(image.headers.get("cache-control") == "private, no-store",
          "страница 281: документ кэшируется публично")
    thumb = client.get(f"/api/sources/{source}/pages/281/image?variant=thumb")
    check(thumb.status_code == 200 and len(thumb.content) < len(image.content),
          "превью не меньше полной страницы")

    first = page_images.render_page(source, 281, "full")
    stamp = first.stat().st_mtime
    page_images.render_page(source, 281, "full")
    check(first.stat().st_mtime == stamp, "повторный рендер перезаписал кэш")

    text_pages = {p["page"] for p in outline["pages"]}
    missing = [n for n in range(1, outline["page_count"] + 1) if n not in text_pages]
    check(missing, "нет страницы без текста для проверки оригинала")
    empty = missing[0]
    page = ok(client.get(f"/api/sources/{source}/pages/{empty}"),
              label="страница без текста")
    check(page["text_available"] is False and not page["chunks"],
          "страница без текста вернула текст")
    check(page["image"] and page["image"]["full"], "у страницы без текста нет оригинала")
    check(client.get(f"/api/sources/{source}/pages/9999/image").status_code == 404,
          "картинка вне диапазона не дала 404")

    old = os.environ.get("DOCUMENT_ORIGINALS")
    os.environ["DOCUMENT_ORIGINALS"] = "off"
    try:
        check(client.get(f"/api/sources/{source}").status_code == 404,
              "при DOCUMENT_ORIGINALS=off оглавление осталось доступно")
        check(client.get(f"/api/sources/{source}/pages/{empty}/image").status_code == 404,
              "при DOCUMENT_ORIGINALS=off картинка осталась доступна")
    finally:
        if old is None:
            os.environ.pop("DOCUMENT_ORIGINALS", None)
        else:
            os.environ["DOCUMENT_ORIGINALS"] = old


# ---------------------------------------------------------------- 9d2. станция

def t_station_status() -> None:
    st = ok(client.get("/api/station/status"), label="GET /api/station/status")
    check(st["skill"]["name"] == "Цифровой механик",
          f"станция: навык {st['skill'].get('name')}")
    check(st["device"].get("online") is True, "станция: устройство не в сети")
    check(len(st.get("commands") or []) == 5,
          f"станция: команд {len(st.get('commands') or [])}")

    before = int(st["sync"]["count"])
    sync = ok(client.post("/api/station/sync"), label="POST /api/station/sync")
    check(sync["sync"]["count"] == before + 1, "станция: синхронизация не учтена")
    check(len(sync.get("steps") or []) == 3, "станция: нет шагов синхронизации")

    cmd = ok(client.post("/api/station/commands", json={"id": "check_vehicle"}),
             label="POST /api/station/commands")
    check(cmd["metrics"]["commands_total"] >= 1, "станция: команда не учтена")
    check(client.post("/api/station/commands", json={"id": "unknown"}).status_code == 400,
          "станция: неизвестная команда не отклонена")


# ---------------------------------------------------------------- 9d3. OCR, перевод, коды

def t_ocr_and_translation_guards() -> None:
    from app.ocr.pages import usable_text
    from app.rag import translation

    check(usable_text("Проверить зазор в клапанном механизме и затяжку гаек"),
          "OCR: нормальный текст признан мусором")
    check(not usable_text("A\n\nB\n\nC\n\nD\n\nE\n\nF\n\nG\n\nH"),
          "OCR: чертёж с буквами признан текстом")
    check(not usable_text("|Col1|Col2|Col3|Col4|Col5|Col6|Col7|Col8|Col9|Col10|"
                          "|Col11|Col12|Col13|Col14|Col15|Col16|Col17|Col18|Col19|Col20"),
          "OCR: пустая таблица признана текстом")

    check(translation.numbers_ok("Зазор 0,20 мм", "Зазор 0,20 мм"),
          "перевод: одинаковые числа не прошли проверку")
    check(not translation.numbers_ok("Зазор 0,20 мм", "Зазор 0,30 мм"),
          "перевод: подмена числа не замечена")


def t_fault_codes() -> None:
    db.execute("DELETE FROM fault_codes")
    db.execute(
        "INSERT INTO fault_codes (id,spn,fmi,code,title,description,severity,actions,"
        "source_id,page,engines,vin_prefixes,status,version,created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("fc-test", 100, 1, "F-100-1", "Низкое давление масла",
         "Сигнал низкого давления", "high", "Проверить датчик;Проверить насос",
         "zmz409-rk", 142, "ЗМЗ-40905.10", "X123", "active", "1", db.now()))
    db.execute("UPDATE vehicles SET vin='X123TEST' WHERE id='A001MC178'")
    hit = ok(client.get("/api/fault-codes?spn=100&fmi=1&vehicle_id=A001MC178"),
             label="GET /api/fault-codes")
    check(hit["catalog"] == 1 and len(hit["items"]) == 1, f"коды: {hit}")
    check(hit["items"][0]["applicability"] == "confirmed", "код не подтверждён для VIN")
    miss = ok(client.get("/api/fault-codes?spn=100&fmi=1&vehicle_id=T976XB47"),
              label="коды: чужой двигатель")
    check(not miss["items"], "код чужого двигателя не отфильтрован")
    unknown = ok(client.get("/api/fault-codes?spn=999"), label="коды: нет совпадений")
    check(unknown["catalog"] == 1 and not unknown["items"], "пустой поиск кодов сломан")


# ---------------------------------------------------------------- 9e. цитаты и страницы в чате

def t_chat_citations() -> None:
    vehicle = db.one("SELECT * FROM vehicles WHERE id='A001MC178'")
    session = db.one("SELECT * FROM sessions WHERE vehicle_id='A001MC178'"
                     " ORDER BY checked_at DESC LIMIT 1")
    answer = v6.answer_question(vehicle, session, "Как проверить гидротолкатели?")
    check(answer.get("answer") and "с. " in answer["answer"],
          f"детерминированный ответ без ссылки на страницу: {answer.get('answer')}")
    check(all(c.get("source_id") for c in answer.get("citations", [])),
          "в цитатах ответа нет source_id")

    hits = orchestrator.call_tool("search_manuals", {
        "vehicle_id": vehicle["id"], "engine_model": vehicle["engine"],
        "query": "гидротолкатели"})
    check(hits.get("results") and all(r.get("source_id") and r.get("title")
                                     for r in hits["results"]),
          "поиск не отдаёт source_id/title в результатах")

    page = orchestrator.call_tool("get_page", {
        "vehicle_id": vehicle["id"], "source_id": "ЗМЗ-40904/40905 РЭ", "page": 142})
    check(page.get("pages") and page["pages"][0]["source_id"] == "zmz409-rk",
          f"get_page не прочитал страницу: {page}")
    check(orchestrator.call_tool("get_page", {
        "vehicle_id": vehicle["id"], "source_id": "yamz536-re", "page": 1}).get("error"),
        "get_page разрешил чужой двигатель")

    cites = [{"source_id": "a", "manual": "A", "page": 142, "span": "зазор 0,20 мм"},
             {"source_id": "b", "manual": "B", "page": 999, "span": "другое"}]
    final = orchestrator._finalize_answer("Проверить зазор 0,20 мм (с. 142).", cites)
    check([c["page"] for c in final["citations"]] == [142],
          f"неиспользованная страница осталась в цитатах: {final['citations']}")
    check(final["validation"]["numbers_ok"] is True,
          f"подтверждённое число попало в неподтверждённые: {final['validation']}")
    bad = orchestrator._finalize_answer("Зазор 0,60 мм (с. 142).", cites)
    check(bad["validation"]["numbers_ok"] is False,
          "неподтверждённое число не помечено")
    rng = orchestrator._finalize_answer(
        "Прослушать на 2000…3000 об/мин (с. 143).",
        [{"source_id": "a", "manual": "A", "page": 143,
          "span": "на изменяющемся интервале 2000…3000 об/мин"}])
    check(rng["validation"]["numbers_ok"] is True,
          f"диапазон чисел ошибочно признан неподтверждённым: {rng['validation']}")
    span_cites = [{"source_id": "a", "manual": "A", "page": 142, "span": "текст"},
                  {"source_id": "a", "manual": "A", "page": 143, "span": "текст"}]
    span = orchestrator._finalize_answer("См. стр. 142–143.", span_cites)
    check([c["page"] for c in span["citations"]] == [142, 143],
          f"диапазон страниц потерял вторую страницу: {span['citations']}")


# ---------------------------------------------------------------- 10. старый контур

def t_legacy_contour() -> None:
    check(client.get("/app").status_code == 200, "старый кабинет /app не открывается")
    check(client.get("/v6").status_code == 200, "кабинет /v6 не открывается")
    ok(client.get("/api/vehicles"), label="GET /api/vehicles")
    ok(client.post("/api/demo/run"), label="POST /api/demo/run")
    check(index.chunks, "индекс руководств пуст")


# ---------------------------------------------------------------- 11. сводка и база знаний

def t_chief_and_knowledge() -> None:
    chief = ok(client.get("/api/chief"), label="GET /api/chief")
    summary = ok(client.get("/api/v6/summary"), label="GET /api/v6/summary")
    check(chief["counts"] == summary["counts"], "chief: counts расходятся со сводкой v6")
    check(chief["priority"] == summary["priority"], "chief: приоритетный список расходится")
    check(isinstance(chief.get("tickets"), int), "chief: нет счётчика заявок")
    check(sum(chief["counts"].values()) == 50, f"chief: сумма статусов {chief['counts']}")

    knowledge = ok(client.get("/api/knowledge"), label="GET /api/knowledge")
    check(knowledge["stats"]["manuals"] == 6 and len(knowledge["manuals"]) == 6,
          f"knowledge: не 6 руководств: {knowledge['stats']}")
    check(3000 <= knowledge["stats"]["chunks"] <= 3200, f"knowledge: чанков {knowledge['stats']}")
    counts = {engine: len(titles) for engine, titles in knowledge["by_engine"].items()}
    check(counts == {"ЯМЗ-236М2": 2, "ЯМЗ-536": 2, "ЗМЗ-5234.10": 1,
                     "ЗМЗ-40904.10": 1, "ЗМЗ-40905.10": 1},
          f"knowledge: разбивка по двигателям {counts}")


# ---------------------------------------------------------------- 12. документы по двигателю

def t_engine_documents() -> None:
    catalog = ok(client.get("/api/documents"), label="GET /api/documents (каталог)")["items"]
    manual_ids = {item for ids in ALLOWED_IDS.values() for item in ids}
    found = [d for d in catalog if d.get("id") in manual_ids]
    check({d["id"] for d in found} == manual_ids,
          f"documents: в каталоге {[d['id'] for d in found]} != {manual_ids}")
    check(all(not d.get("vehicle_id") for d in found),
          "documents: руководство помечено как документ машины")

    for engine, expected in ALLOWED_IDS.items():
        vehicle = vehicle_for(engine)
        docs = ok(client.get("/api/documents", params={"vehicle_id": vehicle["id"]}),
                  label=f"GET /api/documents ({engine})")["items"]
        manuals = [d for d in docs if d.get("kind") == "руководство"]
        check({d["id"] for d in manuals} == expected,
              f"{engine}: документы {[d['id'] for d in manuals]} != {expected}")
        check(all(d.get("scope") == f"model:{engine}" for d in manuals),
              f"{engine}: чужой scope в документах")

    # Неизвестная машина: пустой список, а не весь каталог руководств.
    unknown = ok(client.get("/api/documents", params={"vehicle_id": "NOPE"}),
                 label="GET /api/documents (неизвестная машина)")
    check(unknown["items"] == [], f"documents: неизвестная машина вернула {len(unknown['items'])} документов")


# ---------------------------------------------------------------- 13. загрузка: своя машина, поиск, каталог

def t_upload_scope_and_priority() -> None:
    vehicle = vehicle_for("ЯМЗ-236М2")
    other = vehicle_for("ЯМЗ-236М2", exclude=vehicle["id"])
    knowledge_before = ok(client.get("/api/knowledge"), label="GET /api/knowledge (до загрузки)")

    body = ("Проверка зазоров клапанов и давления масла в загруженном документе этой машины. "
            "Контрольный текст для проверки области видимости.")
    uploaded = ok(client.post(f"/api/vehicles/{vehicle['id']}/documents",
                              files={"file": ("scope-note.txt", body.encode("utf-8"), "text/plain")}),
                  label="upload документа машины")
    source_id = uploaded["source_id"]
    check(uploaded["chunks"] >= 1, f"upload: чанков {uploaded['chunks']}")

    own = ok(client.get("/api/documents", params={"vehicle_id": vehicle["id"]}),
             label="GET документов своей машины")["items"]
    check(any(d.get("source_id") == source_id for d in own), "upload: документ не виден своей машине")
    foreign = ok(client.get("/api/documents", params={"vehicle_id": other["id"]}),
                 label="GET документов чужой машины")["items"]
    check(not any(d.get("source_id") == source_id for d in foreign),
          "upload: документ утёк в другую машину")

    # Загруженный документ — не руководство: каталог и статистика не меняются.
    knowledge_after = ok(client.get("/api/knowledge"), label="GET /api/knowledge (после загрузки)")
    check(knowledge_after["stats"] == knowledge_before["stats"],
          f"knowledge: загрузка изменила статистику руководств: {knowledge_after['stats']}")
    check(all(m["id"] != source_id for m in knowledge_after["manuals"]),
          "knowledge: загруженный документ попал в каталог руководств")

    page = ok(client.get(f"/api/sources/{source_id}/pages/1"), label="GET страницы загруженного документа")
    check(page["chunks"] and page["chunks"][0]["scope"] == f"vehicle:{vehicle['id']}",
          "upload: страница не привязана к машине")

    # Приоритет: тот же чанк с vehicle_id получает ровно +6.0 к BM25.
    query = "зазоров клапанов давления масла"
    plain = {c["chunk_id"]: c["score"] for c in
             index.search(vehicle["engine"], query, top_k=len(index.chunks))}
    boosted = {c["chunk_id"]: c["score"] for c in
               index.search(vehicle["engine"], query, top_k=len(index.chunks),
                            vehicle_id=vehicle["id"])}
    own_chunks = [c["chunk_id"] for c in index.chunks
                  if c.get("vehicle_id") == vehicle["id"] and c["manual_id"] == source_id]
    check(own_chunks, "upload: чанки документа не попали в индекс")
    for chunk_id in own_chunks:
        check(chunk_id in plain and chunk_id in boosted, "upload: документ выпал из поиска")
        check(abs((boosted[chunk_id] - plain[chunk_id]) - 6.0) < 0.002,
              f"upload: приоритет документа машины не применяется к {chunk_id}")

    # Агент реально использует документ машины: цитата из него попадает в ответ.
    chat = ok(client.post("/api/chat", json={
        "vehicle_id": vehicle["id"], "demo": True,
        "message": "что сказано про зазоры клапанов и давление масла в документе?"}),
        label="chat по документу машины")
    citations = chat["reply"].get("citations") or []
    check(any(c.get("manual") == "scope-note.txt" for c in citations),
          f"chat: документ машины не процитирован: {[(c.get('manual'), c.get('page')) for c in citations]}")

    # Удаление источника: файл, чанки и цитаты исчезают.
    deleted = ok(client.delete(f"/api/vehicles/{vehicle['id']}/documents/{uploaded['document_id']}"),
                 label="DELETE документа машины")
    check(deleted.get("chunks_removed", 0) >= 1, f"delete: чанки не удалены {deleted}")
    after = ok(client.get("/api/documents", params={"vehicle_id": vehicle["id"]}),
               label="GET документов после удаления")["items"]
    check(not any(d.get("source_id") == source_id for d in after), "delete: документ остался в карточке")
    check(not any(c.get("source_id") == source_id for c in index.chunks),
          "delete: чанки остались в индексе")
    chat2 = ok(client.post("/api/chat", json={
        "vehicle_id": vehicle["id"], "demo": True,
        "message": "что сказано про зазоры клапанов в документе?"}),
        label="chat после удаления документа")
    check(not any(c.get("manual") == "scope-note.txt" for c in (chat2["reply"].get("citations") or [])),
          "delete: удалённый документ всё ещё цитируется")


# ---------------------------------------------------------------- 14. переиндексация сохраняет загрузки

def t_reindex_preserves_uploads() -> None:
    original_data_dir = settings.data_dir
    original_manuals_dir = os.environ.get("MANUALS_DIR")
    tmp = pathlib.Path(_TMP) / "reindex-data"
    (tmp / "knowledge").mkdir(parents=True, exist_ok=True)
    vehicle_chunk = {
        "chunk_id": "T976XB47-doc-keep-p001-00", "manual_id": "T976XB47-doc-keep",
        "manual": "keep.txt", "title": "keep.txt", "engines": ["ЯМЗ-536"],
        "engine": "ЯМЗ-536", "pdf_page": 1, "vehicle_id": "T976XB47",
        "text": "Проверка давления масла и зазоров клапанов в документе машины.",
    }
    (tmp / "knowledge" / "manuals.jsonl").write_text(
        json.dumps(vehicle_chunk, ensure_ascii=False) + "\n", encoding="utf-8")
    empty_manuals = pathlib.Path(_TMP) / "no-pdfs"
    empty_manuals.mkdir(exist_ok=True)
    try:
        settings.data_dir = tmp
        os.environ["MANUALS_DIR"] = str(empty_manuals)
        ingest_manuals.main()
        rows = [json.loads(line) for line in
                (tmp / "knowledge" / "manuals.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        # без PDF индекс не перезаписывается: рабочий файл остаётся как был
        check(len(rows) == 1, f"reindex: индекс изменён без PDF ({len(rows)} строк)")
        check(any(r.get("vehicle_id") == "T976XB47" for r in rows),
              "reindex: документ машины потерян")
        check(any(r.get("chunk_id") == vehicle_chunk["chunk_id"] for r in rows),
              "reindex: чанк документа машины потерян")
    finally:
        settings.data_dir = original_data_dir
        if original_manuals_dir is None:
            os.environ.pop("MANUALS_DIR", None)
        else:
            os.environ["MANUALS_DIR"] = original_manuals_dir


# ---------------------------------------------------------------- 15. демо не вызывает LLM

class _TripClient:
    """Любая попытка создать HTTP-клиент модели в демо — провал теста."""

    def __init__(self, *args, **kwargs) -> None:
        raise AssertionError("демо-режим сделал сетевой вызов модели")

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def t_demo_no_llm() -> None:
    vehicle = last_with("anomaly")
    video_calls: list[str] = []

    def trip(*args, **kwargs):
        video_calls.append("llm")
        raise AssertionError("демо-режим вызвал LLM")

    original_chat, original_embed = orchestrator.adapter.chat, orchestrator.adapter.embed
    original_vision_client = vision.httpx.Client
    before = telemetry.summary()["calls"]
    orchestrator.adapter.chat = trip
    orchestrator.adapter.embed = trip
    vision.httpx.Client = _TripClient
    try:
        responses = [
            client.post("/api/chat", json={"vehicle_id": vehicle["id"],
                                          "message": "что проверить по давлению масла?"}),
            client.post("/api/v6/agent", json={"vehicle_id": vehicle["id"],
                                              "session_id": vehicle["session_id"],
                                              "message": "что проверить?"}),
            client.post("/api/v6/ask", json={"vehicle_id": vehicle["id"],
                                            "session_id": vehicle["session_id"],
                                            "message": "давление масла"}),
            client.post("/api/demo/run", params={"vehicle_id": vehicle["id"]}),
            client.get("/api/capabilities"),
            client.post("/api/photo", files={"file": ("p.png", b"\x89PNG\r\n\x1a\n", "image/png")}),
        ]
        for response in responses:
            check(response.status_code == 200,
                  f"demo: {response.request.url.path} -> {response.status_code}: {response.text[:200]}")
        demo = responses[3].json()
        check(demo["blocks"].get("demo") is True, "demo: нет флага demo")
        check(demo["blocks"].get("cost", {}).get("rub") == 0.0, "demo: стоимость не 0")

        # Явный demo=true в «локальном» режиме с настроенным ключом тоже не ходит в модель.
        original_mode = settings.mode
        original_url, original_key = settings.llm_base_url, settings.llm_api_key
        try:
            settings.mode, settings.llm_base_url, settings.llm_api_key = "local", "http://fake", "test"
            for path, body in (
                ("/api/chat", {"vehicle_id": vehicle["id"], "message": "давление масла", "demo": True}),
                ("/api/v6/agent", {"vehicle_id": vehicle["id"], "session_id": vehicle["session_id"],
                                   "message": "давление масла", "demo": True}),
            ):
                response = client.post(path, json=body)
                check(response.status_code == 200,
                      f"demo=true: {path} -> {response.status_code}: {response.text[:200]}")
        finally:
            settings.mode, settings.llm_base_url, settings.llm_api_key = (
                original_mode, original_url, original_key)

        check(not video_calls, "demo: был вызов LLM")
        check(telemetry.summary()["calls"] == before, "demo: вызовы модели попали в телеметрию")
    finally:
        orchestrator.adapter.chat, orchestrator.adapter.embed = original_chat, original_embed
        vision.httpx.Client = original_vision_client


# ---------------------------------------------------------------- 16. пустая база

def t_empty_db_endpoints() -> None:
    empty = pathlib.Path(_TMP) / "empty.db"
    original = db.DB_PATH
    try:
        db.DB_PATH = empty
        db.init()
        for path in ("/api/vehicles", "/api/chief", "/api/knowledge", "/api/v6/summary"):
            data = ok(client.get(path), label=f"GET {path} на пустой БД")
            check(isinstance(data, dict), f"{path}: ответ не объект")
    finally:
        db.DB_PATH = original

    # Каталог знаний работает и без stats.json: статистика берётся из индекса.
    original_data_dir = settings.data_dir
    no_stats = pathlib.Path(_TMP) / "no-stats"
    (no_stats / "knowledge").mkdir(parents=True, exist_ok=True)
    try:
        settings.data_dir = no_stats
        data = ok(client.get("/api/knowledge"), label="GET /api/knowledge без stats.json")
        check(data["stats"]["manuals"] == 6 and len(data["manuals"]) == 6,
              f"knowledge без stats.json: {data['stats']}")
    finally:
        settings.data_dir = original_data_dir


# ---------------------------------------------------------------- runner

TESTS = (
    t_mock_ml_contract,
    t_mock_toir_contract,
    t_three_statuses,
    t_risk_rules,
    t_check_feedback,
    t_checklist_quality,
    t_ticket_409_and_anomaly,
    t_refusal,
    t_engine_isolation,
    t_numbers_verified,
    t_page_summary_fleet,
    t_import_idempotent,
    t_orchestrator,
    t_run_inspection,
    t_inspection_request_without_ml,
    t_workflow_chain,
    t_workflow_without_session,
    t_page_images,
    t_station_status,
    t_ocr_and_translation_guards,
    t_fault_codes,
    t_chat_citations,
    t_legacy_contour,
    t_chief_and_knowledge,
    t_engine_documents,
    t_demo_no_llm,
    t_empty_db_endpoints,
    t_upload_scope_and_priority,
    t_reindex_preserves_uploads,
)

_ORIGINAL_HTTPX = v6.httpx


def main() -> int:
    seed.main()
    db.init()
    import_v6.main()
    v6.httpx = SimpleNamespace(Client=_Client)
    failed = []
    print(f"smoke_v6: {len(TESTS)} проверок, данные в {_TMP}")
    try:
        for test in TESTS:
            try:
                test()
            except Exception as exc:  # noqa: BLE001
                failed.append(test.__name__)
                print(f"FAIL  {test.__name__}: {exc}")
                if os.getenv("SMOKE_TRACE"):
                    traceback.print_exc()
            else:
                print(f"ok    {test.__name__}")
    finally:
        v6.httpx = _ORIGINAL_HTTPX
    print()
    if failed:
        print(f"ПРОВАЛЕНО: {len(failed)}/{len(TESTS)} -> {', '.join(failed)}")
        return 1
    print(f"Все {len(TESTS)} проверок прошли.")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)
    sys.exit(code)
