"""Оркестратор агента: инструменты ML, RAG, ТОиР и память; выбор инструмента моделью."""
from __future__ import annotations

import json
import time

from app.agent import v6
from app.core.config import settings
from app.llm import adapter
from app.rag.manuals import index
from app.storage import db

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "diagnose_vehicle",
            "description": "Получить результат акустической диагностики по vehicle_id и session_id",
            "parameters": {"type": "object", "properties": {
                "vehicle_id": {"type": "string"}, "session_id": {"type": "string"}},
                "required": ["vehicle_id", "session_id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_manuals",
            "description": ("Найти процедуры и нормативы в руководстве двигателя "
                            "и в документах этой машины (акты, наряды)"),
            "parameters": {"type": "object", "properties": {
                "engine_model": {"type": "string"}, "query": {"type": "string"}},
                "required": ["engine_model", "query"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Создать заявку на дефектовку в ТОиР по текущему отклонению",
            "parameters": {"type": "object", "properties": {
                "vehicle_id": {"type": "string"}, "session_id": {"type": "string"},
                "conclusion": {"type": "string"}},
                "required": ["vehicle_id", "session_id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_vehicle_history",
            "description": "История проверок и заявок по автомобилю",
            "parameters": {"type": "object", "properties": {"vehicle_id": {"type": "string"}},
                           "required": ["vehicle_id"]},
        },
    },
]


def _vehicle(vehicle_id: str) -> dict | None:
    return db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))


def _session(vehicle_id: str, session_id: str) -> dict | None:
    return db.one("SELECT * FROM sessions WHERE vehicle_id=? AND session_id=?", (vehicle_id, session_id))


def _constrain(name: str, args: dict, vehicle: dict, session_id: str) -> dict:
    """Аргументы инструмента не должны уводить агента на чужую машину или двигатель."""
    if name in ("diagnose_vehicle", "create_ticket", "get_vehicle_history"):
        args = {**args, "vehicle_id": vehicle["id"]}
    if name in ("diagnose_vehicle", "create_ticket") and session_id:
        args = {**args, "session_id": session_id}
    if name == "search_manuals":
        args = {**args, "engine_model": vehicle.get("engine", ""),
                "vehicle_id": vehicle.get("id", "")}
    return args


def call_tool(name: str, args: dict) -> dict:
    started = time.perf_counter()
    try:
        if name == "diagnose_vehicle":
            vehicle = _vehicle(args["vehicle_id"])
            session = _session(args["vehicle_id"], args.get("session_id", ""))
            if not vehicle or not session:
                return {"error": "машина или проверка не найдены"}
            return v6.build_verdict(vehicle, session)
        if name == "search_manuals":
            hits = index.search(args.get("engine_model", ""), args.get("query", ""),
                                top_k=5, vehicle_id=args.get("vehicle_id", ""))
            return {"results": [{"manual": h["manual"], "page": h["pdf_page"],
                                 "scope": "Авто" if h.get("vehicle_id") else "Руководство",
                                 "text": h["text"][:300], "score": h["score"]} for h in hits]}
        if name == "create_ticket":
            vehicle = _vehicle(args["vehicle_id"])
            session = _session(args["vehicle_id"], args.get("session_id", ""))
            if not vehicle or not session:
                return {"error": "машина или проверка не найдены"}
            verdict = v6.build_verdict(vehicle, session)
            if not verdict.get("request_allowed"):
                return {"error": "для этого статуса заявка не формируется"}
            payload = v6.ticket_payload(vehicle, session, verdict, args.get("conclusion", ""))
            if not payload["references"]:
                return {"error": "в руководстве нет ссылок на процедуру — заявка не сформирована"}
            result = v6.send_ticket(payload)
            db.execute("INSERT INTO tickets (id,ticket_id,vehicle_id,session_id,payload,created_at)"
                       " VALUES (?,?,?,?,?,?)",
                       (db.new_id("tkt"), result["ticket_id"], args["vehicle_id"],
                        args.get("session_id", ""), json.dumps(payload, ensure_ascii=False), db.now()))
            return {"ticket_id": result["ticket_id"], "status": result.get("status", "created")}
        if name == "get_vehicle_history":
            sessions = db.rows("SELECT session_id, status, anomaly_type, anomaly_title, checked_at"
                               " FROM sessions WHERE vehicle_id=? ORDER BY checked_at DESC LIMIT 5",
                               (args["vehicle_id"],))
            tickets = db.rows("SELECT ticket_id, session_id, created_at FROM tickets WHERE vehicle_id=?",
                              (args["vehicle_id"],))
            return {"sessions": sessions, "tickets": tickets}
        return {"error": f"неизвестный инструмент {name}"}
    except Exception as exc:  # noqa: BLE001
        # недоступный ML/ТОиР — это ошибка инструмента, а не падение всего чата
        return {"error": f"инструмент {name} недоступен: {str(exc)[:160]}"}
    finally:
        elapsed = int((time.perf_counter() - started) * 1000)
        TRACE.append({"tool": name, "args": args, "ms": elapsed})


TRACE: list[dict] = []


def _deterministic(message: str, vehicle_id: str, session_id: str) -> dict:
    low = message.lower()
    vehicle = _vehicle(vehicle_id)
    if not vehicle:
        return {"answer": "Машина не найдена.", "citations": [], "refused": True}
    if any(word in low for word in ("заявк", "дефектов", "тоир", "ticket")):
        result = call_tool("create_ticket", {"vehicle_id": vehicle_id, "session_id": session_id,
                                             "conclusion": message})
        if "ticket_id" in result:
            return {"answer": f"Заявка создана, номер {result['ticket_id']}.", "citations": [],
                    "refused": False, "ticket_id": result["ticket_id"]}
        return {"answer": result.get("error", "Не удалось создать заявку."), "citations": [], "refused": True}
    if any(word in low for word in ("истори", "прошл", "раньше")):
        history = call_tool("get_vehicle_history", {"vehicle_id": vehicle_id})
        parts = [f"{s['checked_at'][:10]}: {s['status']}" for s in history.get("sessions", [])[:5]]
        return {"answer": "История проверок: " + "; ".join(parts), "citations": [], "refused": False}
    result = None
    session = _session(vehicle_id, session_id) if session_id else None
    if session:
        result = session
    started = time.perf_counter()
    answer = v6.answer_question(vehicle, result, message)
    if not answer.get("refused"):
        # в демо-режиме поиск по руководству идёт напрямую, но в журнале он тот же инструмент
        TRACE.append({"tool": "search_manuals",
                      "args": {"engine_model": vehicle.get("engine", ""), "query": message},
                      "ms": int((time.perf_counter() - started) * 1000)})
    return answer


def run(message: str, vehicle_id: str, session_id: str = "", use_llm: bool | None = None) -> dict:
    TRACE.clear()
    vehicle = _vehicle(vehicle_id)
    if not vehicle:
        return {"answer": "Машина не найдена.", "citations": [], "refused": True, "tools": []}
    if use_llm is False or not settings.llm_enabled or settings.mode == "demo":
        result = _deterministic(message, vehicle_id, session_id)
        result["tools"] = list(TRACE)
        return result

    system = (
        "Ты агент «Цифровой механик». Выбирай инструменты по запросу: диагностика, поиск по "
        "руководствам двигателя и документам машины (акты ТО, наряды), создание заявки, история. "
        "Документы этой машины важнее общих руководств. Отвечай по-русски и только по данным "
        "инструментов. Формат: 2–4 коротких пункта, до 1200 символов; каждый факт — с документом "
        "и страницей. Не пересказывай найденный фрагмент целиком: выделяй действие и норму. "
        "Если пошаговой процедуры нет — скажи это прямо. Заверши одним конкретным вопросом или "
        "предложением следующего шага."
    )
    user = (f"Автомобиль: {vehicle['name']} {vehicle['plate']}, двигатель {vehicle.get('engine')}. "
            f"Проверка: {session_id or 'не выбрана'}. Вопрос: {message}")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    citations = []
    try:
        for _ in range(3):
            data = adapter.chat(messages, step="agent", request_id="agent",
                                tools=TOOLS, max_tokens=600, temperature=0.1,
                                vehicle_id=vehicle.get("id", ""))
            choice = data["choices"][0]["message"]
            calls = choice.get("tool_calls") or []
            if not calls:
                return {"answer": (choice.get("content") or "").strip(), "citations": citations,
                        "refused": False, "tools": list(TRACE)}
            messages.append({"role": "assistant", "content": choice.get("content") or "",
                             "tool_calls": calls})
            for call in calls:
                name = call["function"]["name"]
                args = json.loads(call["function"].get("arguments") or "{}")
                args = _constrain(name, args, vehicle, session_id)
                result = call_tool(name, args)
                if name == "search_manuals":
                    citations += [{"manual": r["manual"], "page": r["page"]} for r in result.get("results", [])[:3]]
                if name == "diagnose_vehicle":
                    citations += [{"manual": c["manual"], "page": c["page"]} for c in result.get("citations", [])[:3]]
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": json.dumps(result, ensure_ascii=False)[:4000]})
        return {"answer": "Не удалось завершить ответ.", "citations": citations,
                "refused": True, "tools": list(TRACE)}
    except Exception as exc:  # noqa: BLE001
        result = _deterministic(message, vehicle_id, session_id)
        result["tools"] = list(TRACE)
        result["llm_error"] = str(exc)[:200]
        return result
