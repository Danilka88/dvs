"""Оркестратор агента: инструменты ML, RAG, ТОиР и память; выбор инструмента моделью."""
from __future__ import annotations

import json
import re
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
            "name": "get_page",
            "description": ("Прочитать полный текст страницы руководства или документа машины. "
                            "Вызывай после поиска, если процедура продолжается на следующей странице."),
            "parameters": {"type": "object", "properties": {
                "source_id": {"type": "string"}, "page": {"type": "integer"}},
                "required": ["source_id", "page"]},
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
    if name in ("diagnose_vehicle", "create_ticket", "get_vehicle_history", "get_page"):
        args = {**args, "vehicle_id": vehicle["id"]}
    if name in ("diagnose_vehicle", "create_ticket") and session_id:
        args = {**args, "session_id": session_id}
    if name == "search_manuals":
        args = {**args, "engine_model": vehicle.get("engine", ""),
                "vehicle_id": vehicle.get("id", "")}
    return args


def _canonical_source_id(value: str) -> str:
    for chunk in index.chunks:
        if chunk.get("manual_id") == value or chunk.get("manual") == value:
            return chunk["manual_id"]
    return value


def _allowed_source_ids(vehicle: dict) -> set[str]:
    engine = vehicle.get("engine", "")
    allowed: set[str] = set()
    for chunk in index.chunks:
        if chunk.get("vehicle_id") == vehicle["id"]:
            allowed.add(chunk["manual_id"])
        elif chunk.get("engine") == engine or engine in (chunk.get("engines") or []):
            allowed.add(chunk["manual_id"])
    return allowed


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
                                top_k=8, vehicle_id=args.get("vehicle_id", ""))
            return {"results": [{"source_id": h["manual_id"], "manual": h["manual"],
                                 "title": h.get("title", ""), "page": h["pdf_page"],
                                 "scope": "Авто" if h.get("vehicle_id") else "Руководство",
                                 "text": h["text"][:1200], "score": h["score"]} for h in hits]}
        if name == "get_page":
            vehicle = _vehicle(args["vehicle_id"])
            source_id = _canonical_source_id(str(args.get("source_id") or ""))
            try:
                page = int(args.get("page") or 0)
            except (TypeError, ValueError):
                page = 0
            if not vehicle or page < 1:
                return {"error": "нужны source_id и номер страницы"}
            if source_id not in _allowed_source_ids(vehicle):
                return {"error": "источник не относится к двигателю или документам этой машины"}
            pages, seen = [], set()
            for offset in (0, 1):
                number = page + offset
                chunks = index.page(source_id, number)
                if not chunks or number in seen:
                    continue
                seen.add(number)
                pages.append({
                    "source_id": source_id, "page": number,
                    "manual": chunks[0]["manual"], "title": chunks[0].get("title", ""),
                    "text": " ".join(c["text"] for c in chunks)[:4000],
                })
            if not pages:
                return {"error": "страница не найдена"}
            return {"pages": pages}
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


_PAGE_REF = re.compile(
    r"(?:стр\.?|с\.)\s*(\d{1,4})(?:\s*[…–—-]\s*(\d{1,4}))?", re.I)
_NUM_UNIT = re.compile(
    r"\d+(?:[.,]\d+)?(?:\s*[…–—-]\s*\d+(?:[.,]\d+)?)?\s*"
    r"(?:мм/с|кПа|МПа|бар|кгс/см2|Н·м|Нм|км|мм|°C|%|об/мин|мин|с)(?![а-яёa-z])",
    re.I,
)


def _norm_num(value: str) -> str:
    value = re.sub(r"\s+", "", value or "").replace(",", ".")
    return re.sub(r"\.{2,}|…|[–—-]", "…", value)


def _citation(manual: str = "", page=0, source_id: str = "", title: str = "",
              span: str = "") -> dict:
    return {"source_id": source_id or "", "manual": manual or "", "title": title or "",
            "page": int(page or 0), "span": (span or "")[:4000]}


def _dedupe_citations(citations: list[dict]) -> list[dict]:
    """Одна цитата на страницу, но с самым полным текстом фрагмента."""
    by_key: dict[tuple, dict] = {}
    order: list[tuple] = []
    for item in citations:
        page = int(item.get("page") or 0)
        if not page:
            continue
        key = (item.get("source_id") or item.get("manual") or "", page)
        current = by_key.get(key)
        if current is None:
            by_key[key] = dict(item)
            order.append(key)
        elif len(item.get("span") or "") > len(current.get("span") or ""):
            current["span"] = item.get("span", "")
    return [by_key[key] for key in order]


def _finalize_answer(answer: str, citations: list[dict]) -> dict:
    """Связать ответ со страницами и проверить числа по найденным фрагментам.

    Это не блокирует ответ, а честно помечает, что часть чисел не подтверждена
    указанными страницами. Неиспользованные источники в чипы не попадают.
    """
    citations = _dedupe_citations(citations)
    pages = {int(n) for pair in _PAGE_REF.findall(answer or "") for n in pair if n}
    if pages:
        relevant = [c for c in citations if int(c["page"]) in pages]
        if relevant:
            citations = relevant
    support = " ".join(c.get("span", "") for c in citations).lower()
    support_norm = _norm_num(support)
    unsupported = []
    for value in _NUM_UNIT.findall(answer or ""):
        if _norm_num(value) not in support_norm:
            unsupported.append(value)
    warning = ""
    if unsupported:
        warning = "Часть чисел не найдена в указанных фрагментах — сверьте по оригиналу."
    elif citations and not pages:
        warning = "В ответе нет ссылок на страницы — источники показаны без привязки."
    public_citations = [{**c, "span": (c.get("span") or "")[:240]} for c in citations]
    return {
        "answer": answer,
        "citations": public_citations,
        "validation": {
            "numbers_ok": not unsupported,
            "unsupported_numbers": sorted(set(unsupported))[:6],
            "pages_in_answer": sorted(pages),
            "warning": warning,
        },
    }


def run(message: str, vehicle_id: str, session_id: str = "", use_llm: bool | None = None) -> dict:
    TRACE.clear()
    vehicle = _vehicle(vehicle_id)
    if not vehicle:
        return {"answer": "Машина не найдена.", "citations": [], "refused": True, "tools": []}
    if use_llm is False or not settings.llm_enabled or settings.mode == "demo":
        result = _deterministic(message, vehicle_id, session_id)
        result = {**result, **_finalize_answer(result.get("answer", ""),
                                               result.get("citations", [])),
                  "tools": list(TRACE)}
        return result

    system = (
        "Ты агент «Цифровой механик». Выбирай инструменты по запросу: диагностика, поиск по "
        "руководствам двигателя и документам машины (акты ТО, наряды), создание заявки, история. "
        "Документы этой машины важнее общих руководств. Отвечай по-русски и только по данным "
        "инструментов.\n\n"
        "Если вопрос про порядок проверки, ремонта или регулировки — оформи ответ так:\n"
        "### Порядок проверки\n"
        "1. Одно конкретное действие. — Пояснение, что и зачем (документ, стр. N).\n"
        "2. Следующее действие. — Пояснение (документ, стр. N).\n"
        "Один шаг — одно действие. Не объединяй прогрев, прослушивание и повтор в один пункт.\n"
        "Если процедура продолжается на следующей странице — вызови get_page и прочитай её.\n"
        "Для остальных вопросов — 2–4 коротких пункта.\n\n"
        "Каждый факт и число — с документом и страницей. Не добавляй источники, которые не "
        "использовал. Если пошаговой процедуры или нормы нет — прямо скажи, чего не хватает. "
        "До 1800 символов. Заверши одним конкретным вопросом или предложением следующего шага."
    )
    user = (f"Автомобиль: {vehicle['name']} {vehicle['plate']}, двигатель {vehicle.get('engine')}. "
            f"Проверка: {session_id or 'не выбрана'}. Вопрос: {message}")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    citations = []
    try:
        for _ in range(5):
            data = adapter.chat(messages, step="agent", request_id="agent",
                                tools=TOOLS, max_tokens=900, temperature=0.1,
                                vehicle_id=vehicle.get("id", ""))
            choice = data["choices"][0]["message"]
            calls = choice.get("tool_calls") or []
            if not calls:
                final = _finalize_answer((choice.get("content") or "").strip(), citations)
                return {**final, "refused": False, "tools": list(TRACE)}
            messages.append({"role": "assistant", "content": choice.get("content") or "",
                             "tool_calls": calls})
            for call in calls:
                name = call["function"]["name"]
                args = json.loads(call["function"].get("arguments") or "{}")
                args = _constrain(name, args, vehicle, session_id)
                result = call_tool(name, args)
                if name == "search_manuals":
                    citations += [
                        _citation(r.get("manual", ""), r.get("page"), r.get("source_id", ""),
                                  r.get("title", ""), r.get("text", ""))
                        for r in result.get("results", [])[:4]
                    ]
                if name == "diagnose_vehicle":
                    citations += [
                        _citation(c.get("manual", ""), c.get("page"),
                                  c.get("source_id") or c.get("manual_id")
                                  or _canonical_source_id(c.get("manual", "")),
                                  c.get("title", ""), c.get("span", ""))
                        for c in result.get("citations", [])[:4]
                    ]
                if name == "get_page":
                    citations += [
                        _citation(p.get("manual", ""), p.get("page"), p.get("source_id", ""),
                                  p.get("title", ""), p.get("text", ""))
                        for p in result.get("pages", [])
                    ]
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": json.dumps(result, ensure_ascii=False)[:12000]})
        return {"answer": "Не удалось завершить ответ.", "citations": _dedupe_citations(citations),
                "refused": True, "tools": list(TRACE)}
    except Exception as exc:  # noqa: BLE001
        result = _deterministic(message, vehicle_id, session_id)
        result = {**result, **_finalize_answer(result.get("answer", ""),
                                               result.get("citations", [])),
                  "tools": list(TRACE)}
        result["llm_error"] = str(exc)[:200]
        return result
