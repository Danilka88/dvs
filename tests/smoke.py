"""Смоук-тест бэкенда «Цифрового механика»: контракты HTTP + юнит-проверки.

Запуск:  .venv/bin/python tests/smoke.py

Токены LLM не тратятся: ключ и адрес провайдера очищаются до импорта приложения,
эмбеддинги/OCR/vision выключены, Ollama указывает на закрытый порт. Проверяются только
детерминированные пути: /api/demo/run, правила (rules), BM25, чат без модели,
экономика, источники, миграция старой БД.

Тест поднимает собственные временные DATA_DIR/LOG_DIR и наполняет их scripts/seed.py,
поэтому не трогает боевую базу, индекс и логи.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import tempfile
import traceback
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="dm-smoke-")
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
    DOCUMENT_ORIGINALS="all",
)

from fastapi.testclient import TestClient  # noqa: E402

from app.agent import pipeline, v6  # noqa: E402
from app.core import telemetry  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.main import app  # noqa: E402
from app.rag.bm25 import Corpus, tokenize  # noqa: E402
from app.storage import db  # noqa: E402
from scripts import seed  # noqa: E402

client = TestClient(app, raise_server_exceptions=bool(os.getenv("SMOKE_RAISE")))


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


DEMO_FEATURES = {"vibration_mm_s": 7.8, "oil_pressure_kpa": 210,
                 "compression_bar": [24.1, 23.8, 22.9, 24.0]}

# ---------------------------------------------------------------- helpers

UPLOADED: dict = {}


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


# ---------------------------------------------------------------- HTTP: базовое

def t_health() -> None:
    data = ok(client.get("/health"), label="GET /health")
    check(data.get("status") == "ok", "/health: status != ok")
    check("mode" in data and "llm" in data, "/health: нет полей mode/llm")
    check(data["llm"] is False, "/health: в тестах LLM должна быть выключена")


def t_capabilities() -> None:
    data = ok(client.get("/api/capabilities"), label="GET /api/capabilities")
    check(isinstance(data.get("items"), list) and data["items"], "capabilities: пустой список")
    check(data.get("mode") == "demo", "capabilities: mode должен быть demo из окружения")
    keys = {item.get("key") for item in data["items"]}
    check({"llm", "bm25", "vector"} <= keys, f"capabilities: нет ключей {keys}")
    by_key = {item["key"]: item for item in data["items"]}
    check(by_key["ocr"]["status"] == "off",
          "capabilities: OCR заявлен доступным, хотя распознавание не реализовано")
    check(by_key["vision"]["status"] == "off",
          "capabilities: vision заявлен доступным в демо без модели")


def t_vehicles() -> None:
    data = ok(client.get("/api/vehicles"), label="GET /api/vehicles")
    check(data.get("total", 0) >= 1, "vehicles: машина из seed не найдена")
    ids = [item.get("id") for item in data["items"]]
    check("veh-001" in ids, f"vehicles: нет veh-001 в {ids}")
    ok(client.get("/api/vehicles/veh-001"), label="GET /api/vehicles/veh-001")
    card = client.get("/api/vehicles/veh-001").json()
    check("documents" in card and "history" in card, "vehicles/{id}: нет documents/history")
    ok(client.get("/api/vehicles/nope"), 404, label="GET /api/vehicles/nope")
    ok(client.get("/api/vehicles/nope/diagnosis"), 404, label="GET диагноз несуществующей машины")


def t_demo_run() -> None:
    data = ok(client.post("/api/demo/run", params={"vehicle_id": "T976XB47"}), label="POST /api/demo/run")
    blocks = data["blocks"]
    check(blocks.get("demo") is True, "demo: нет флага demo")
    check(bool(blocks["diagnosis"].get("lead")), "demo: пустое заключение")
    check(len(blocks.get("citations", [])) > 0, "demo: нет цитат из руководства")
    check(all(c.get("pdf_page") for c in blocks["citations"]), "demo: цитата без страницы")
    check(len(blocks.get("checklist", [])) > 0, "demo: пустой чек-лист")
    stages = [row["stage"] for row in blocks.get("trace", [])]
    check("DEMO" in stages, f"demo: в trace нет DEMO: {stages}")
    check(blocks.get("cost", {}).get("rub") == 0.0, "demo: без LLM стоимость должна быть 0")


def t_economics() -> None:
    data = ok(client.get("/api/economics"), label="GET /api/economics")
    for key in ("calls", "input_tokens", "output_tokens", "cost_rub", "saved_rub", "by_step"):
        check(key in data, f"economics: нет поля {key} даже при пустом логе")
    check(data["calls"] == 0, "economics: демо-прогон не должен писать вызовы модели")


def t_economics_xlsx() -> None:
    response = client.get("/api/economics/export.xlsx")
    ok(response, label="GET /api/economics/export.xlsx")
    check(response.content[:2] == b"PK", "xlsx: ответ не похож на zip/xlsx")
    check("spreadsheetml" in response.headers.get("content-type", ""), "xlsx: неверный content-type")


def t_inspections() -> None:
    # Единый контур: вердикт строится по результату Mock ML, а не по признакам осмотра
    data = ok(client.post("/api/inspections", json={"vehicle_id": "T976XB47"}),
              label="POST /api/inspections")
    blocks = data["blocks"]
    diagnosis = blocks["diagnosis"]
    check(diagnosis["risk"] in ("high", "medium"), "inspections: ожидался риск high/medium")
    check(len(blocks["checklist"]) >= 3, "inspections: чек-лист короче ожидаемого")
    check(len(blocks["citations"]) >= 1, "inspections: нет ссылок на руководство")
    check(all(c["pdf_page"] for c in blocks["citations"]), "inspections: ссылка без страницы")
    ok(client.get(f"/api/diagnosis/{data['diagnosis_id']}"), label="GET /api/diagnosis/{id}")
    ok(client.get("/api/vehicles/T976XB47/diagnosis"), label="GET /api/vehicles/{id}/diagnosis")

    # Машина без записи акустической диагностики: честный 409, а не выдуманный диагноз
    client.post("/api/vehicles", json={"id": "veh-no-session", "name": "Без записи"})
    ok(client.post("/api/inspections", json={"vehicle_id": "veh-no-session"}),
       409, label="POST /api/inspections без записи ML")


def t_inspections_edge_cases() -> None:
    ok(client.post("/api/inspections", json={}), 422, label="POST /api/inspections {}")
    ok(client.post("/api/inspections", json={"vehicle_id": "nope"}),
       404, label="POST /api/inspections (неизвестная машина)")
    ok(client.post("/api/inspections", content=b"{oops", headers={"Content-Type": "application/json"}),
       422, label="POST /api/inspections (битый JSON)")


def t_vehicles_create() -> None:
    ok(client.post("/api/vehicles", json={}), 400, label="POST /api/vehicles {}")
    ok(client.post("/api/vehicles", json={"name": None}), 400, label="POST /api/vehicles (name=null)")
    ok(client.post("/api/vehicles", json={"name": "Тест", "year": "не год"}),
       400, label="POST /api/vehicles (year не число)")
    data = ok(client.post("/api/vehicles", json={"id": "veh-smoke", "name": "Тестовая",
                                                "year": "2020", "mileage": "1000"}),
              label="POST /api/vehicles (валидный)")
    check(data.get("id") == "veh-smoke", "vehicles: не вернулся id")
    card = ok(client.get("/api/vehicles/veh-smoke"), label="GET созданной машины")
    check(card.get("year") == 2020 and card.get("mileage") == 1000,
          "vehicles: числовые поля не приведены к int")
    check(card.get("is_demo") == 1,
          "vehicles: машина, созданная в демо-режиме, не помечена как демо")

    # Повторное создание с тем же id не должно терять vin/is_demo
    db.save_vehicle({"id": "veh-keep", "name": "До", "engine": "MAN D26",
                     "vin": "X9", "is_demo": 1})
    updated = ok(client.post("/api/vehicles", json={"id": "veh-keep", "name": "После"}),
                 label="POST /api/vehicles (существующий id)")
    check(updated.get("updated") is True, "vehicles: повторный id не помечен как обновление")
    card = ok(client.get("/api/vehicles/veh-keep"), label="GET обновлённой машины")
    check(card.get("name") == "После", "vehicles: имя не обновилось")
    check(card.get("vin") == "X9" and card.get("is_demo") == 1,
          f"vehicles: частичный payload затёр vin/is_demo: {card.get('vin')}, {card.get('is_demo')}")
    check(card.get("engine") == "MAN D26", "vehicles: частичный payload затёр двигатель")


# ---------------------------------------------------------------- HTTP: документы

def t_upload() -> None:
    ok(client.post("/api/vehicles/T976XB47/documents",
                   files={"file": ("empty.txt", b"", "text/plain")}), 400, label="upload пустого файла")
    ok(client.post("/api/vehicles/T976XB47/documents",
                   files={"file": ("big.txt", b"x" * (1024 * 1024 + 10), "text/plain")}),
       413, label="upload файла больше лимита")
    ok(client.post("/api/vehicles/T976XB47/documents",
                   files={"file": ("bad.pdf", b"not a pdf at all", "application/pdf")}),
       400, label="upload битого PDF")

    body = "Проверка насоса: давление на холостом ходу.\n\nВторой абзац про ремень генератора."
    data = ok(client.post("/api/vehicles/T976XB47/documents",
                          files={"file": ("smoke-note.txt", body.encode("utf-8"), "text/plain")}),
              label="upload текстового файла")
    check(data.get("pages") >= 1 and data.get("chunks") >= 1, f"upload: странные счётчики {data}")
    source_id = data["source_id"]
    UPLOADED["source_id"] = source_id

    page = ok(client.get(f"/api/sources/{source_id}/pages/1"), label="GET страницы источника")
    check(page["chunks"] and page["chunks"][0]["scope"] == "vehicle:T976XB47",
          "источник: чанк не привязан к машине")
    check("Проверка насоса" in page["chunks"][0]["text"], "источник: текст страницы потерян")
    check(all("_tokens" not in c for c in page["chunks"]),
          "источник: служебные токены BM25 утекли в API")

    # Документ виден только этой машине
    docs = ok(client.get("/api/documents", params={"vehicle_id": "T976XB47"}),
              label="GET /api/documents машины")["items"]
    check(any(d.get("source_id") == source_id for d in docs),
          "upload: документ не появился в карточке машины")
    others = ok(client.get("/api/documents", params={"vehicle_id": "A427MA78"}),
                label="GET /api/documents другой машины")["items"]
    check(not any(d.get("source_id") == source_id for d in others),
          "upload: документ утёк в другую машину")

    # Повторная загрузка того же файла не плодит дубликаты
    again = ok(client.post("/api/vehicles/T976XB47/documents",
                           files={"file": ("smoke-note.txt", body.encode("utf-8"), "text/plain")}),
               label="повторный upload того же файла")
    check(again.get("document_id") == data["document_id"], "повторный upload создал новый документ")
    check(again.get("duplicate") is True, "повторный upload не помечен как duplicate")


def t_upload_traversal() -> None:
    # id машины «..» не существует → 404, и ничего не пишется вне каталога источников
    ok(client.post("/api/vehicles/%2e%2e/documents",
                   files={"file": ("../../evil.txt", b"payload", "text/plain")}),
       404, label="upload с id = ..")
    knowledge = settings.knowledge_dir
    sources = knowledge / "sources"
    stray = [p for p in knowledge.rglob("doc-*") if p.is_file() and sources not in p.parents]
    check(not stray, f"upload: файлы записаны вне каталога источников: {stray}")
    check(not any(".." in part for p in knowledge.rglob("*") for part in p.parts),
          "upload: имя файла/каталога содержит «..»")


def t_documents_and_requests() -> None:
    diag = ok(client.post("/api/inspections", json={"vehicle_id": "T976XB47"}),
              label="POST /api/inspections (для заявки)")
    request = ok(client.post("/api/requests", json={"diagnosis_id": diag["diagnosis_id"]}),
                 label="POST /api/requests")
    check(request.get("status") == "draft", "requests: статус должен быть draft")
    payload = request["payload"]
    check(payload.get("anomaly_type") == "F11", f"requests: тип отклонения не из ML: {payload.get('anomaly_type')}")
    check(bool(payload.get("conclusion")), "requests: пустое заключение")
    check(bool(payload.get("references")), "requests: нет ссылок на руководство")
    sent = ok(client.post(f"/api/requests/{request['id']}/send"), label="POST /api/requests/{id}/send")
    check(sent.get("status") == "sent", "requests: статус не sent")
    check(sent.get("number", "").startswith("TKT-"), "requests: нет номера заявки ТОиР")
    check(sent.get("delivered") is True, "requests: доставка в мок ТОиР не подтверждена")
    items = ok(client.get("/api/requests"), label="GET /api/requests")["items"]
    check(any(item["id"] == request["id"] for item in items), "requests: заявка не попала в список")
    ok(client.post("/api/requests", json={"diagnosis_id": "nope"}), 404, label="POST /api/requests (404)")
    ok(client.post("/api/feedback", json={}), label="POST /api/feedback {}")
    ok(client.get("/api/demo/scenarios"), label="GET /api/demo/scenarios")
    ok(client.post("/api/photo", files={"file": ("photo.txt", b"text", "text/plain")}),
       400, label="POST /api/photo (не картинка)")
    photo = ok(client.post("/api/photo", files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n", "image/png")}),
               label="POST /api/photo (без vision)")
    check(photo.get("analyzed") is False,
          "photo: без vision-модели ответ не должен выглядеть как разбор снимка")
    check("не анализировался" in (photo.get("description") or ""), "photo: нет честного пояснения")


def t_sources_api() -> None:
    outline = ok(client.get("/api/sources/cummins-isf28"), label="GET /api/sources/{id}")
    check(outline.get("total", 0) >= 1 and outline.get("pages"), "sources: пустое оглавление")
    check(all({"page", "section"} <= set(p) for p in outline["pages"]), "sources: страница без полей")
    ok(client.get("/api/sources/nope"), 404, label="GET несуществующего источника")
    ok(client.get("/api/sources/cummins-isf28/pages/9999"), 404,
       label="GET несуществующей страницы")


def t_chat() -> None:
    ok(client.post("/api/chat", json={"vehicle_id": "T976XB47", "message": "   "}), 400,
       label="POST /api/chat (пустое сообщение)")

    # Нет диагноза: отвечаем, а не 500
    data = ok(client.post("/api/chat", json={"vehicle_id": "T976XB47", "message": "что проверить?"}),
              label="POST /api/chat без диагноза")
    check(bool(data["reply"]["text"].strip()), "chat: пустой ответ без диагноза")
    check(data["reply"].get("source") == "agent", "chat: ответ должен идти через агента")

    # Несуществующий диагноз — тоже не 500
    data = ok(client.post("/api/chat", json={"vehicle_id": "T976XB47", "diagnosis_id": "nope",
                                            "message": "почему вибрация?"}),
              label="POST /api/chat с несуществующим диагнозом")
    check(bool(data["reply"]["text"].strip()), "chat: пустой ответ при неизвестном диагнозе")

    diag = ok(client.post("/api/inspections", json={"vehicle_id": "T976XB47"}),
              label="POST /api/inspections (для чата)")
    data = ok(client.post("/api/chat", json={"vehicle_id": "T976XB47",
                                            "diagnosis_id": diag["diagnosis_id"],
                                            "message": "что проверить по EGR?"}),
              label="POST /api/chat по диагнозу")
    reply = data["reply"]
    check(len(reply["text"]) > 40, f"chat: слишком короткий ответ: {reply['text'][:80]}")
    check(reply.get("citations"), "chat: ответ без ссылок на руководство")
    check(all(c.get("manual") and c.get("page") for c in reply["citations"]),
          "chat: цитата без документа или страницы")

    history = ok(client.get("/api/chat/T976XB47"), label="GET /api/chat/{vehicle_id}")["items"]
    roles = [m["role"] for m in history]
    check("user" in roles and "agent" in roles, "chat: сообщения не сохраняются в истории")


def t_demo_answers() -> None:
    """Демо-прогон сохраняется и повторяется без выдуманных вопросов."""
    data = ok(client.post("/api/demo/run", params={"vehicle_id": "T976XB47"}),
              label="POST /api/demo/run (для ответов)")
    diagnosis_id = data["diagnosis_id"]
    before = ok(client.get(f"/api/diagnosis/{diagnosis_id}"), label="GET демо-диагноза")
    check(before["blocks"]["diagnosis"]["lead"] == data["blocks"]["diagnosis"]["lead"],
          "demo: диагноз не сохранился в БД")
    check(before["blocks"]["questions"] == [], "demo: в вердикте ML не должно быть выдуманных вопросов")

    # Ответы на несуществующие вопросы не должны менять вердикт
    answer = ok(client.post(f"/api/diagnosis/{diagnosis_id}/answers", json={"answers": {"q1": "a"}}),
                label="POST ответов на демо-диагноз")
    check(answer["blocks"]["diagnosis"]["confidence"] == before["blocks"]["diagnosis"]["confidence"],
          "answers: посторонний ответ изменил уверенность")

    # Повторный демо-прогон по той же машине даёт тот же вердикт
    again = ok(client.post("/api/demo/run", params={"vehicle_id": "T976XB47"}),
               label="Повторный POST /api/demo/run")
    check(again["blocks"]["diagnosis"]["lead"] == data["blocks"]["diagnosis"]["lead"],
          "demo: повторный прогон изменил вердикт")


def t_economics_calls() -> None:
    telemetry.log_call(request_id="smoke-calls", step="chat", model="m", provider="llm",
                       usage={"prompt_tokens": 10, "completion_tokens": 5}, latency_ms=7)
    data = ok(client.get("/api/economics/calls"), label="GET /api/economics/calls")
    check(isinstance(data.get("items"), list) and data["items"], "calls: пустой список вызовов")
    check(data["items"][0].get("step") in ("chat", "diagnose"), "calls: нет шага вызова")
    clamped = ok(client.get("/api/economics/calls", params={"limit": -5}),
                 label="GET /api/economics/calls?limit=-5")
    check(len(clamped["items"]) == 1, "calls: отрицательный limit отрезал историю")


def t_login_honest() -> None:
    data = ok(client.post("/api/auth/login", json={"login": "mechanic", "password": "x",
                                                  "role": "root", "mode": "local"}),
              label="POST /api/auth/login")
    check(data.get("verified") is False, "login: демо-вход выдаёт себя за проверенный")
    check(data.get("role") == "mechanic", "login: произвольная роль не отфильтрована")
    check(data.get("mode") == "demo", "login: режим взят из запроса, а не из настроек сервера")


def t_model_isolation() -> None:
    """Чужие нормативы не подставляются: КамАЗ не получает диагноз по Cummins."""
    kamaz = pipeline.build_blocks({"vehicle_id": "veh-kamaz",
                                   "features": {"vibration_mm_s": 7.8, "oil_pressure_kpa": 210}},
                                  use_llm=False)
    names = [c["name"] for c in kamaz["diagnosis"]["causes"]]
    check(all("Подшипник" not in n for n in names), f"kamaz: причины Cummins у КамАЗа: {names}")
    lead = kamaz["diagnosis"]["lead"]
    check(("Нет норматива" in lead) or ("Отклонений" in lead),
          f"kamaz: вывод не должен быть про Cummins: {lead}")
    check(all("cummins" not in c["source_id"] for c in kamaz["citations"]), "kamaz: цитаты Cummins")
    check(all("118" not in (s.get("target") or "") for s in kamaz["suggestions"]),
          "kamaz: подсказка ссылается на страницу Cummins")

    cummins = pipeline.build_blocks({"vehicle_id": "veh-001",
                                     "features": {"vibration_mm_s": 7.8, "oil_pressure_kpa": 210}},
                                    use_llm=False)
    check(cummins["diagnosis"]["risk"] == "high", "cummins: риск должен остаться high")
    check(any("Подшипник" in c["name"] for c in cummins["diagnosis"]["causes"]),
          "cummins: пропала причина по подшипнику")

    # Подсказка ведёт на реальную страницу своего руководства, а не на выдуманный id
    targets = [s.get("target") for s in cummins["suggestions"]]
    check(any(str(t).startswith("source:cummins-isf28:") for t in targets),
          f"cummins: подсказка без реальной страницы: {targets}")
    acts = [s for s in cummins["suggestions"] if s["action"] == "open_act"]
    check(bool(acts) and acts[0].get("source_id"),
          "cummins: подсказка об истории не ссылается на существующий акт")
    if acts and acts[0].get("source_id"):
        ok(client.get(f"/api/sources/{acts[0]['source_id']}"),
           label="GET источника из подсказки open_act")


def t_enrich_keeps_data() -> None:
    """enrich пересобирает блоки, но не затирает сохранённое пустотой."""
    old = {
        "diagnosis": {"lead": "старый вывод", "confidence": 0.7, "causes": []},
        "inspection": {"vehicle_id": "veh-001", "features": DEMO_FEATURES},
        "cases": [{"count": 9, "title": "устаревший кейс", "note": "x"}],
        "external": [],
        "suggestions": [],
        "citations": [{"source": "x", "pdf_page": 1}],
    }
    enriched = pipeline.enrich(json.loads(json.dumps(old)))
    check(enriched["diagnosis"]["lead"] == "старый вывод", "enrich: переписал диагноз")
    check(len(enriched["facts"]) >= 1, "enrich: факты не добавлены старому диагнозу")
    saved_cases = pipeline._cases("cummins-isf28")
    check(enriched["cases"] == saved_cases and enriched["cases"],
          "enrich: кейсы модели не пересобраны из БД")
    check(all(c["title"] != "устаревший кейс" for c in enriched["cases"]),
          "enrich: устаревший кейс не заменён данными БД")

    # Неизвестная машина: модель не опознана — прежние кейсы и подсказки остаются
    ghost = {"diagnosis": {"lead": "x"}, "inspection": {"vehicle_id": "veh-ghost", "features": {}},
             "cases": [{"count": 1, "title": "кейс", "note": ""}],
             "suggestions": [{"action": "open_act", "title": "подсказка", "why": "", "target": "vehicle"}],
             "external": []}
    enriched = pipeline.enrich(ghost)
    check(enriched["cases"] == [{"count": 1, "title": "кейс", "note": ""}],
          "enrich: кейсы затёрты при неопознанной модели")
    check(enriched["suggestions"] == [{"action": "open_act", "title": "подсказка", "why": "", "target": "vehicle"}],
          "enrich: подсказки затёрты, когда пересобрать не из чего")

    # Старый формат: нет inspection.vehicle_id, но есть model — пересобираем по модели машины
    legacy = {"diagnosis": {"lead": "старый"}, "model": "man-d26",
              "inspection": {"features": DEMO_FEATURES},
              "cases": [{"count": 9, "title": "устаревший кейс", "note": "x"}],
              "suggestions": [{"action": "check_pipe", "title": "x", "why": "y", "target": "source:118"}],
              "external": []}
    enriched = pipeline.enrich(legacy, "veh-man")
    check(enriched["cases"] == [], f"enrich: кейсы Cummins остались у MAN: {enriched['cases']}")
    check(all("118" not in (s.get("target") or "") for s in enriched["suggestions"]),
          f"enrich: старая подсказка на страницу Cummins не заменена: {enriched['suggestions']}")
    check(all(f.get("source_id") == "man-d26" for f in enriched["facts"]),
          "enrich: факты взяты не из нормативов MAN")


def t_migration_old_db() -> None:
    """Старая БД без vin/is_demo мигрирует и принимает новые поля."""
    import sqlite3

    tmp_db = pathlib.Path(_TMP) / "old-schema.db"
    raw = sqlite3.connect(tmp_db)
    raw.executescript(
        "CREATE TABLE vehicles (id TEXT PRIMARY KEY, name TEXT, plate TEXT, year INTEGER,"
        " engine TEXT, mileage INTEGER, last_service TEXT, service_interval TEXT, owner TEXT);"
        "INSERT INTO vehicles (id,name,engine) VALUES ('veh-old','Старая','Cummins ISF 2.8');"
    )
    raw.commit()
    raw.close()

    original = db.DB_PATH
    try:
        db.DB_PATH = tmp_db
        db.init()
        db.init()  # повторный init не должен падать на уже мигрированной схеме
        columns = [r[1] for r in sqlite3.connect(tmp_db).execute("PRAGMA table_info(vehicles)")]
        check("vin" in columns and "is_demo" in columns, f"migration: нет колонок {columns}")
        db.save_vehicle({"id": "veh-old", "name": "Старая", "vin": "X1", "is_demo": 1})
        row = db.one("SELECT vin, is_demo FROM vehicles WHERE id='veh-old'")
        check(row == {"vin": "X1", "is_demo": 1}, f"migration: save_vehicle потерял поля: {row}")
    finally:
        db.DB_PATH = original


def t_capabilities_honest() -> None:
    """BM25 не может быть «on», если индекс не собран."""
    from app.core import capabilities as caps_mod

    original = settings.data_dir
    try:
        empty = pathlib.Path(_TMP) / "empty-data"
        empty.mkdir(parents=True, exist_ok=True)
        settings.data_dir = empty
        data = caps_mod.capabilities()
        by_key = {item["key"]: item for item in data["items"]}
        check(by_key["bm25"]["status"] == "off", "capabilities: bm25 «on» без индекса")
        check("индекс" in by_key["bm25"]["reason"], "capabilities: нет причины отключения bm25")
    finally:
        settings.data_dir = original
    data = caps_mod.capabilities()
    by_key = {item["key"]: item for item in data["items"]}
    check(by_key["bm25"]["status"] == "on", "capabilities: bm25 «off» при собранном индексе")



# ---------------------------------------------------------------- юнит: нормализация

def t_normalization() -> None:
    data = pipeline.intake({"features": {"vibration_mm_s": "7,8", "oil_pressure_kpa": "210",
                                        "compression_bar": ["24,1", 23.8, None]}})
    features = data["features"]
    check(features["vibration_mm_s"] == 7.8, "intake: «7,8» не стало 7.8")
    check(features["oil_pressure_kpa"] == 210.0, "intake: «210» не стало 210.0")
    check(features["compression_spread_bar"] == 0.3, "intake: неверный разброс компрессии")

    data = pipeline.intake({"features": {"vibration_mm_s": None, "oil_pressure_kpa": "нет"}})
    check("нет значения vibration_mm_s" in data["flags"], "intake: нет флага отсутствия вибрации")
    check("значение oil_pressure_kpa не число" in data["flags"], "intake: нет флага нечисла")
    check(data["features"]["oil_pressure_kpa"] is None, "intake: мусор не обнулён")

    # Отсутствующие нормативы не должны ломать оценку
    assessment = pipeline.assess(pipeline.intake({"features": {"vibration_mm_s": 7.8}}), {})
    check(assessment["severity"] == "low",
          "assess: без нормативов модель не выносит числовой вердикт")
    check(assessment["facts"] == [], "assess: без norms.json фактов быть не должно")

    # Деление на ноль в объяснении при norm_max = 0
    explain = pipeline._fallback_explain({"vibration_mm_s": 7.8, "oil_pressure_kpa": 100},
                                         {"causes": []}, {"vibration_mm_s": {"norm_max": 0}})
    check(bool(explain["explain"]), "fallback: объяснение не должно падать при norm_max=0")

    # Битый norms.json не должен ронять диагноз
    norms_path = settings.knowledge_dir / "norms.json"
    saved = norms_path.read_text(encoding="utf-8")
    try:
        norms_path.write_text("{битый", encoding="utf-8")
        pipeline.norms()
        blocks = pipeline.build_blocks({"vehicle_id": "veh-001", "features": {"vibration_mm_s": 7.8}},
                                      use_llm=False)
        check(bool(blocks["diagnosis"]["lead"]), "битый norms.json сломал диагноз")
    finally:
        norms_path.write_text(saved, encoding="utf-8")


# ---------------------------------------------------------------- юнит: BM25

def t_bm25() -> None:
    check(tokenize("Давление масла 250-450 кПа") == ["давление", "масла", "250-450", "кпа"],
          f"tokenize: {tokenize('Давление масла 250-450 кПа')}")

    corpus = Corpus()
    check(len(corpus.chunks) > 0, "bm25: корпус из seed пуст")
    check(corpus.avg_len > 0, "bm25: avg_len должен быть больше нуля")

    hits = corpus.search("давление масла маслоприёмник", scope="model:gaz/next", top_k=3)
    check(hits, "bm25: нет попаданий по запросу из корпуса")
    check(0 < len(hits) <= 3, "bm25: top_k не соблюдён")
    check(all("_tokens" not in h for h in hits), "bm25: служебные токены утекли в ответ")
    check(all({"chunk_id", "pdf_page", "score"} <= set(h) for h in hits), "bm25: неполный чанк")
    check(corpus.search("") == [], "bm25: пустой запрос должен давать []")
    check(corpus.search("абракадабраззз") == [], "bm25: мусорный запрос должен давать []")
    check(corpus.search("давление", scope="vehicle:nope") == [], "bm25: чужой scope должен быть пуст")

    # Корпус из чанков без токенов: раньше мог быть деление на ноль
    empty = pathlib.Path(_TMP) / "zero_tokens.jsonl"
    empty.write_text(json.dumps({"chunk_id": "z", "text": "!!! --- ???"}) + "\n", encoding="utf-8")
    check(Corpus(empty).search("давление") == [], "bm25: корпус без токенов должен давать []")

    # Битая строка индекса не должна ронять весь поиск
    broken = pathlib.Path(_TMP) / "broken.jsonl"
    broken.write_text('{"chunk_id": "a", "text": "давление масла"}\n{битый json\n[]\n',
                      encoding="utf-8")
    corpus_broken = Corpus(broken)
    check(len(corpus_broken.chunks) == 1, "bm25: битые строки индекса не пропущены")
    check(bool(corpus_broken.search("давление")), "bm25: уцелевший чанк не находится")


# ---------------------------------------------------------------- юнит: телеметрия

def t_telemetry() -> None:
    fresh = telemetry.cost_rub(1000, 500)
    cached_only = telemetry.cost_rub(1000, 0, 1000)
    check(fresh > 0, "стоимость: свежий вызов должен стоить больше нуля")
    check(0 <= cached_only < fresh, "стоимость: кэш должен быть дешевле свежего входа")

    before = telemetry.summary()
    telemetry.log_call(request_id="smoke-fresh", step="diagnose", model="m", provider="llm",
                       usage={"prompt_tokens": 1000, "completion_tokens": 500}, latency_ms=100,
                       vehicle_id="T976XB47")
    telemetry.log_call(request_id="smoke-cache", step="diagnose", model="m", provider="cache",
                       usage={"prompt_tokens": 1000, "completion_tokens": 500}, latency_ms=0,
                       cached=True)
    summary = telemetry.summary()
    check(summary["calls"] - before["calls"] == 2,
          f"summary: ждали 2 новых вызова, получили {summary['calls'] - before['calls']}")
    check(summary["cost_rub"] == round(before["cost_rub"] + fresh, 6),
          "summary: стоимость должна считаться только по cost_rub")
    check(summary["saved_rub"] == round(before["saved_rub"] + fresh, 6),
          "summary: saved_rub должен копиться отдельно")
    check(summary["by_step"]["diagnose"]["calls"] >= 2, "summary: нет разбивки по шагам")
    check(summary["by_vehicle"].get("T976XB47", {}).get("calls") == 1,
          "summary: вызов не привязался к машине")

    # Ротация лога не должна терять историю в сводке
    original = telemetry._MAX_BYTES
    try:
        telemetry._MAX_BYTES = 10
        telemetry.rotate_if_needed()
        check(list(settings.log_dir.glob("llm_calls.*.jsonl")), "ротация: файл не переименован")
        after = telemetry.summary()
        check(after["calls"] == summary["calls"],
              "ротация: сводка перестала видеть ротированные записи")
    finally:
        telemetry._MAX_BYTES = original


# ---------------------------------------------------------------- юнит: адаптер (без сети)

class _FakeResponse:
    def __init__(self, status_code: int, body: dict) -> None:
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body, ensure_ascii=False)[:300]

    def json(self) -> dict:
        return self._body


class _FakeClient:
    """Подмена httpx.Client: ни одного сетевого вызова, ни одного токена."""

    queue: list = []
    calls: list = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def post(self, url, headers=None, json=None):
        _FakeClient.calls.append({"url": url, "json": json, "headers": headers or {}})
        if _FakeClient.queue:
            return _FakeClient.queue.pop(0)
        return _FakeResponse(200, {"choices": [{"message": {"content": "{}"}}], "usage": {}})


def t_adapter() -> None:
    adapter = pipeline.adapter
    fake_httpx = adapter.httpx
    original_client = fake_httpx.Client
    settings_backup = (settings.llm_base_url, settings.llm_api_key, settings.daily_token_cap)
    messages = [{"role": "user", "content": "проверка кэша"}]
    ok_body = {
        "choices": [{"message": {"content": json.dumps({"lead": "x", "explain": "y"})}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
    }
    calls_before = telemetry.summary()["calls"]
    try:
        settings.daily_token_cap = 0
        settings.llm_base_url = "http://fake.invalid/v1"
        settings.llm_api_key = "test-key"
        fake_httpx.Client = _FakeClient

        _FakeClient.calls = []
        _FakeClient.queue = [_FakeResponse(200, ok_body)]
        first = adapter.chat(messages, step="diagnose", request_id="smoke-adapter-1")
        check(len(_FakeClient.calls) == 1, "adapter: свежий вызов должен идти в сеть")
        check(first["cached"] is False, "adapter: свежий ответ помечен как кэш")
        check(_FakeClient.calls[0]["headers"].get("Authorization") == "Bearer test-key",
              "adapter: ключ не попал в заголовок")
        check("test-key" not in json.dumps(telemetry.summary(), ensure_ascii=False),
              "adapter: ключ утёк в сводку телеметрии")

        _FakeClient.queue = []
        second = adapter.chat(messages, step="diagnose", request_id="smoke-adapter-2")
        check(len(_FakeClient.calls) == 1, "adapter: кэш не сработал — был повторный вызов сети")
        check(second["cached"] is True and second["latency_ms"] == 0,
              "adapter: попадание в кэш помечено неверно")

        # Другие параметры — другой ключ кэша
        _FakeClient.queue = [_FakeResponse(200, ok_body)]
        adapter.chat(messages, step="diagnose", request_id="smoke-adapter-3", max_tokens=900)
        check(len(_FakeClient.calls) == 2, "adapter: ключ кэша не учитывает max_tokens")

        # 401 не повторяем, 500 — повторяем один раз
        _FakeClient.calls = []
        _FakeClient.queue = [_FakeResponse(401, {"error": "bad key"}), _FakeResponse(401, {"error": "bad key"})]
        raised = False
        try:
            adapter.chat([{"role": "user", "content": "новый запрос"}], step="diagnose", request_id="x")
        except adapter.LLMError:
            raised = True
        check(raised, "adapter: 401 должен приводить к LLMError")
        check(len(_FakeClient.calls) == 1, f"adapter: на 401 лишние повторы: {len(_FakeClient.calls)}")

        _FakeClient.calls = []
        _FakeClient.queue = [_FakeResponse(500, {"error": "boom"}), _FakeResponse(200, ok_body)]
        adapter.chat([{"role": "user", "content": "ещё запрос"}], step="diagnose", request_id="y")
        check(len(_FakeClient.calls) == 2, "adapter: 500 не повторён")

        # Битый файл кэша не должен ломать вызов
        cache_file = pathlib.Path(adapter._cache_path("битый"))
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text("{не json", encoding="utf-8")
        _FakeClient.queue = [_FakeResponse(200, ok_body)]
        adapter.chat([{"role": "user", "content": "битый"}], step="diagnose", request_id="z")

        summary = telemetry.summary()
        # 5 записей: свежий, кэш, другой max_tokens, повтор после 500, битый кэш.
        # 401 в лог не попадает — стоимость нулевая, вызова модели не было.
        check(summary["calls"] - calls_before == 5,
              f"adapter: в лог должны попасть 5 новых вызовов, а не {summary['calls'] - calls_before}")
        check(summary["saved_rub"] > 0, "adapter: попадание в кэш не учтено как saved_rub")
    finally:
        fake_httpx.Client = original_client
        settings.llm_base_url, settings.llm_api_key, settings.daily_token_cap = settings_backup


TESTS = (
    t_health,
    t_capabilities,
    t_vehicles,
    t_demo_run,
    t_economics,
    t_economics_xlsx,
    t_inspections,
    t_inspections_edge_cases,
    t_vehicles_create,
    t_upload,
    t_upload_traversal,
    t_documents_and_requests,
    t_sources_api,
    t_chat,
    t_demo_answers,
    t_economics_calls,
    t_login_honest,
    t_model_isolation,
    t_enrich_keeps_data,
    t_migration_old_db,
    t_capabilities_honest,
    t_normalization,
    t_bm25,
    t_telemetry,
    t_adapter,
)


def seed_v6() -> None:
    """Копирует руководства и парк НейроДВС в тестовую базу.

    В чистом клоне реального индекса нет — берём синтетический фикстур,
    чтобы API-проверки не падали на отсутствующем файле.
    """
    source = ROOT / "data" / "knowledge" / "manuals.jsonl"
    if not source.exists():
        source = ROOT / "tests" / "fixtures" / "manuals_smoke.jsonl"
    if not source.exists():
        return
    shutil.copy2(source, settings.knowledge_dir / "manuals.jsonl")
    stats = ROOT / "data" / "knowledge" / "stats.json"
    if stats.exists():
        shutil.copy2(stats, settings.knowledge_dir / "stats.json")
    from scripts import import_v6
    import_v6.main()
    from app.rag.manuals import index
    index.reload()


def main() -> int:
    seed.main()
    seed_v6()
    original_httpx = v6.httpx
    v6.httpx = SimpleNamespace(Client=_Client)
    failed = []
    print(f"smoke: {len(TESTS)} проверок, данные в {_TMP}")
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
        v6.httpx = original_httpx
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
