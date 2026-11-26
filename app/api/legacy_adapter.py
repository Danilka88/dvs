"""Мост между старым интерфейсом и данными v6.

Старый кокпит продолжает работать, но вердикт, цитаты и заявка берутся из ML и руководств.
"""
from __future__ import annotations

import datetime as dt
import json
import re

from app.agent import check_writer, orchestrator, v6
from app.core.config import settings
from app.rag.manuals import index
from app.storage import db

NUMBER = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:[ \u00A0]\d{3})+(?:[.,]\d+)?"
                    r"|\d+(?:[.,]\d+)?)\s?"
                    r"(?:мм/с|кПа|МПа|бар|мм|Н·м|Нм|км|кгс/см2|°C)")

_SPACES = re.compile(r"\s+")
_LEAD = re.compile(r"^[\s\d.,;:()\-–—]+")
_NUM_RUN = re.compile(r"(?:\b\d+\b[\s,.;]*){3,}")
_SECTION = re.compile(r"(?<=\s)\d{1,2}\.\d{1,2}(?=\s+[А-ЯЁ])")
_STEP = re.compile(r"\b\d{1,2}\s+(?=(?:Проверить|Проверьте|Заменить|Снять|Установить|"
                   r"Отрегулировать|Очистить|Осмотреть|Замерить|Подтянуть|Затянуть)\b)", re.I)
_VERB = re.compile(r"\b(Проверить|Проверьте|Осмотреть|Замерить|Измерить|Прослушать|"
                   r"Очистить|Прочистить|Отрегулировать)\b", re.I)


def _trim(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    return text[:cut if cut > 40 else limit].rstrip(" ,;:") + "…"


def _split_action(text: str) -> tuple[str, str]:
    """Делит длинную выдержку на действие и контекст: мастеру нужен глагол первым."""
    matches = list(_STEP.finditer(text))
    if matches:
        cut = matches[-1]
        action = text[cut.end():].strip(" .;:—–-")
        context = text[:cut.start()].strip(" .;:—–-")
        if len(action) >= 15 and len(context) >= 20:
            context = re.sub(r"\s+\d+\s+См\.?$", "", _trim(context, 240))
            context = re.sub(r"\s+\d+$", "", context)
            return _trim(action, 160), context
    if ":" in text:
        left, right = text.split(":", 1)
        left, right = left.strip(), right.strip()
        if len(left) >= 20 and len(right) >= 20:
            right = re.sub(r"\s+\d+\s+См\.?$", "", _trim(right, 240))
            return _trim(left, 160), re.sub(r"\s+\d+$", "", right)
    return text, ""


def _clean_action(text: str, limit: int = 120) -> str:
    """Убирает номера пунктов и рисунков, склеивает заголовок с первым шагом."""
    value = _SPACES.sub(" ", str(text or "")).strip()
    value = _LEAD.sub("", value)
    value = _NUM_RUN.sub(" ", value)
    value = _SECTION.sub(":", value)
    value = re.sub(r"\s+:", ":", value)
    value = re.sub(r"(?<=[А-Яа-яЁё])-\s+", "-", value)
    value = _SPACES.sub(" ", value).strip(" ,;.")
    verb = _VERB.search(value)
    if verb and verb.start() > 0:
        prefix = value[:verb.start()]
        if len(prefix) <= 80 and not re.search(r"[.!?]\s", prefix):
            value = value[verb.start():]
    if "Порядок работ" in value:
        head, tail = value.split("Порядок работ", 1)
        tail = re.sub(r"^[\s\d.)]+", "", tail).strip()
        value = head.rstrip(" .;:") + (": " + tail if tail else "")
    if len(value) > limit:
        cut = value.rfind(" ", 0, limit)
        value = value[:cut if cut > 40 else limit].rstrip(" ,;:") + "…"
    return value


def manual_map() -> dict[str, str]:
    mapping = {}
    for chunk in index.chunks:
        mapping.setdefault(chunk["manual"], chunk["manual_id"])
    return mapping


def manual_title(manual_id: str) -> str:
    for chunk in index.chunks:
        if chunk["manual_id"] == manual_id:
            return chunk["title"]
    return manual_id


def latest_session(vehicle_id: str) -> dict | None:
    return db.one("SELECT * FROM sessions WHERE vehicle_id=? ORDER BY checked_at DESC LIMIT 1",
                  (vehicle_id,))


def session_by_id(vehicle_id: str, session_id: str) -> dict | None:
    return db.one("SELECT * FROM sessions WHERE vehicle_id=? AND session_id=?",
                  (vehicle_id, session_id))


def risk_word(risk: str) -> str:
    return {"high": "высокий", "medium": "средний", "low": "низкий"}.get(risk, "низкий")


def _facts(citations: list[dict]) -> list[dict]:
    facts, seen = [], set()
    for citation in citations[:2]:
        page = citation.get("pdf_page") or citation.get("page")
        source_id = citation.get("source_id") or ""
        if not source_id or not page:
            continue
        chunks = index.page(source_id, page)
        for chunk in chunks:
            for match in NUMBER.findall(chunk["text"]):
                value = re.sub(r"\s+", " ", match).strip()
                if value in seen:
                    continue
                seen.add(value)
                facts.append({"value": value, "label": citation.get("source", ""), "page": page,
                              "source_id": source_id})
                if len(facts) >= 6:
                    return facts
    return facts



STATUS_RU = {"normal": "норма", "anomaly": "отклонение", "check_failed": "сбой проверки"}
QUALITY_RU = {"good": "хорошее", "bad": "плохое", "medium": "среднее",
              "warning": "предупреждение"}


def _trace(vehicle: dict, session: dict, verdict: dict, citations: list[dict],
           checklist: list[dict], demo: bool = False) -> list[dict]:
    """Пошаговая трассировка: что сделал каждый этап и что это значит для механика."""
    ml = verdict.get("ml") or {}
    status = verdict["status"]
    engine = vehicle.get("engine", "")
    score = ml.get("anomaly_score")
    parts = [f"статус {STATUS_RU.get(status, status)}"]
    if ml.get("anomaly_type"):
        parts.append(f"{ml['anomaly_type']} «{ml.get('anomaly_title', '')}»")
    if score is not None:
        parts.append(f"оценка отклонения {score:.2f}".replace(".", ","))
    confidence = ml.get("confidence")
    parts.append(f"уверенность {round(confidence * 100)}%" if confidence is not None else "уверенность —")
    parts.append(f"качество сигнала {QUALITY_RU.get(ml.get('signal_quality'), ml.get('signal_quality') or '—')}")
    meanings = {
        "anomaly": ("ML находит отклонение в записи и определяет его тип. "
                    "Он не назначает ремонт и не подставляет нормативы — это делает следующий шаг."),
        "normal": ("ML подтверждает, что запись соответствует исправному двигателю. "
                   "Ремонт не требуется, поэтому нормы и процедуры не ищутся."),
        "check_failed": ("ML не смог разобрать запись: сигнал непригоден. "
                         "Это не дефект двигателя, поэтому вердикта и заявки нет."),
    }
    steps: list[dict] = [{
        "stage": "ML",
        "title": "Акустическая диагностика",
        "detail": "Mock ML: " + "; ".join(parts) + ".",
        "meaning": meanings.get(status, meanings["anomaly"]),
        "source": f"Mock ML · проверка {session.get('session_id', '')}",
    }]
    if status == "anomaly":
        unique_pages = {(c["source"], c["pdf_page"]) for c in citations}
        pages = ", ".join(f"{src} стр. {page}" for src, page in list(unique_pages)[:4])
        steps.append({
            "stage": "RAG",
            "title": "Поиск в руководстве двигателя",
            "detail": (f"{engine}: опорных страниц — {len(unique_pages)}"
                       + (f" ({pages})." if pages else ".")),
            "meaning": ("Поиск ограничен руководством этого двигателя. "
                        "Нормативы другой модели в ответ не попадают."),
            "source": "индекс руководств",
        })
        verified = sum(1 for c in checklist if c.get("verified") is True)
        without = sum(1 for c in checklist if c.get("verified") is None)
        if checklist:
            detail = (f"Проверок: {len(checklist)}; числа подтверждены на указанной странице: "
                      f"{verified} из {len(checklist)}")
            if without:
                detail += f"; без числовых нормативов: {without}"
        else:
            detail = "Проверок в руководстве не найдено — сверять числа нечего"
        steps.append({
            "stage": "VERIFY",
            "title": "Сверка чисел со страницей",
            "detail": detail + ".",
            "meaning": ("Каждое число проверяется на вхождение в текст указанной страницы. "
                        "Если числа там нет, оно не выдаётся как норматив."),
            "source": "текст PDF",
        })
        score_text = (f"{ml.get('anomaly_score'):.2f}".replace(".", ",")
                      if ml.get("anomaly_score") is not None else "—")
        conf_text = (f"{round(ml['confidence'] * 100)}%"
                     if ml.get("confidence") is not None else "—")
        if not verdict.get("request_allowed"):
            request_text = "Заявка не формируется для этого статуса."
        elif not citations:
            request_text = "Заявка недоступна: нет проверенных источников."
        elif not checklist:
            request_text = ("Заявка возможна по результату ML, но проверок в руководстве "
                            "не найдено — потребуется дефектовка.")
        else:
            request_text = "Заявка разрешена: есть проверки и источники."
        steps.append({
            "stage": "VERDICT",
            "title": "Вердикт и заявка",
            "detail": (f"Риск {risk_word(verdict.get('risk', 'low'))}: оценка отклонения "
                       f"{score_text}, уверенность ML {conf_text}. "
                       "Высокий риск — оценка ≥ 0,70 и уверенность ≥ 0,70. " + request_text),
            "meaning": ("Вердикт собирается из результата ML и проверок руководства. "
                        "Заявка создаётся только при отклонении и только при наличии источников."),
            "source": "правила агента",
        })
    elif status == "normal":
        steps.append({
            "stage": "VERDICT",
            "title": "Вердикт",
            "detail": "Отклонений не выявлено. Заявка не требуется, процедуры ремонта не ищутся.",
            "meaning": "При норме агенту нечего проверять по руководству: это не дефект.",
            "source": "правила агента",
        })
    else:
        steps.append({
            "stage": "VERDICT",
            "title": "Вердикт",
            "detail": (f"Качество сигнала {QUALITY_RU.get(ml.get('signal_quality'), ml.get('signal_quality') or '—')}. "
                       "Заключение не формируется, заявка не создаётся."),
            "meaning": ("Сбой проверки — это не дефект двигателя, а непригодная запись. "
                        "Нужна повторная проверка."),
            "source": "правила агента",
        })
    if demo:
        steps.append({
            "stage": "DEMO",
            "title": "Демо-режим",
            "detail": "Ответ собран из записанной проверки. Модель не вызывалась, стоимость 0 ₽.",
            "meaning": "Демо показывает тот же вердикт без сети и расхода лимитов.",
            "source": "фикстура",
        })
    return steps


def verdict_blocks(vehicle: dict, session: dict, demo: bool | None = None) -> dict:
    verdict = v6.build_verdict(vehicle, session)
    mapping = manual_map()
    status = verdict["status"]
    demo = settings.mode == "demo" if demo is None else demo
    base = {
        "request_id": f"v6-{vehicle['id']}-{session['session_id']}",
        "model": vehicle.get("engine", ""),
        "session_id": session["session_id"],
        "demo": demo,
        "inspection": {"vehicle_id": vehicle["id"],
                       "features": {}, "flags": []},
        "cost": {"rub": 0.0},
    }
    if status == "normal":
        base.update({
            "abstain": False,
            "diagnosis": {
                "lead": "Значимых отклонений не обнаружено.",
                "explain": verdict["ml"].get("description", ""),
                "risk": "low", "confidence": verdict["ml"].get("confidence") or 0.5,
                "causes": [{"name": "Отклонений не выявлено", "p": 1.0, "check": False,
                            "basis": "Акустическая картина соответствует исправному двигателю."}],
                "consequence": "Можно продолжать эксплуатацию, плановое ТО по регламенту.",
                "source": "ml",
                "causes_note": "вердикт Mock ML",
                "confidence_basis": "результат ML",
                "untrusted_note": verdict.get("untrusted_note", ""),
            },
            "citations": [], "checklist": [], "questions": [], "facts": [], "cases": [],
            "suggestions": [{"action": "open_act", "title": "История проверок машины",
                             "why": "прошлые сессии", "target": "history"}],
            "trace": _trace(vehicle, session, verdict, [], [], demo),
        })
        return base
    if status == "check_failed":
        base.update({
            "abstain": True,
            "diagnosis": {
                "lead": "Сбой проверки: запись непригодна.",
                "explain": verdict["ml"].get("description", ""),
                "risk": "low", "confidence": 0.0,
                "causes": [{"name": "Запись непригодна", "p": 0.0, "check": False,
                            "basis": "Качество сигнала не позволяет сделать вывод."}],
                "consequence": "Заключение о двигателе не формируется. Повторите запись.",
                "source": "ml", "causes_note": "вердикт Mock ML",
                "confidence_basis": "нет пригодного сигнала",
                "untrusted_note": verdict.get("untrusted_note", ""),
            },
            "citations": [], "checklist": [], "questions": [], "facts": [], "cases": [],
            "suggestions": [{"action": "repeat", "title": "Повторить запись",
                             "why": "сбой проверки", "target": "repeat"}],
            "trace": _trace(vehicle, session, verdict, [], [], demo),
        })
        return base

    citations = []
    for item in verdict.get("citations", []):
        citations.append({
            "id": f"c{len(citations) + 1}",
            "source_id": mapping.get(item["manual"], ""),
            "source": item["manual"],
            "section": item.get("title", ""),
            "pdf_page": item["page"],
            "label_page": item["page"],
            "span": item.get("span", ""),
            "scope": "vehicle" if item.get("vehicle_id") else "model",
            "score": item.get("score"),
            "bbox": None,
        })
    citation_by_page = {c["pdf_page"]: c["id"] for c in citations}
    page_facts: dict[tuple[str, int], list[str]] = {}
    checklist = []
    for check in verdict.get("checks", []):
        page = check["page"]
        designation = check.get("manual", "")
        source_id = mapping.get(designation, "")
        key = (source_id, page)
        if key not in page_facts:
            citation = {"source_id": source_id, "source": designation, "pdf_page": page}
            values = [f["value"] for f in _facts([citation])] if source_id else []
            seen_values, unique = set(), []
            for value in values:
                if value not in seen_values:
                    seen_values.add(value)
                    unique.append(value)
            page_facts[key] = unique[:4]
        full_text = _clean_action(check["text"], limit=400)
        action, context = _split_action(full_text)
        if not action:
            continue
        if action[0].islower():
            first = action.split(" ", 1)[0].lower()
            verbs = ("провер", "замен", "снят", "установ", "очист", "прочист",
                     "отрегулир", "подтян", "затян", "замер", "промы", "проду",
                     "подсоедин", "осмотр", "слит", "залить", "смаз")
            if not any(first.startswith(stem) for stem in verbs):
                continue  # обрывок таблицы, а не действие
            action = action[0].upper() + action[1:]
        checklist.append({
            "action": action,
            "full": full_text,
            "detail": context,
            "norm": "",
            "numbers": page_facts[key],
            "source": designation,
            "scope": "vehicle" if check.get("vehicle_id") else "model",
            "source_id": check.get("manual_id") or source_id,
            "page": page,
            "citation_id": citation_by_page.get(page),
            "minutes": 10,
            "verified": check.get("numbers_verified"),
            "ocr": bool(check.get("ocr")),
        })
    if checklist:
        checklist = check_writer.rewrite(vehicle, verdict, checklist)
    suggestions = []
    if verdict.get("request_allowed"):
        suggestions.append({"action": "create_request", "title": "Сформировать заявку",
                            "why": "по проверкам из руководства", "target": "request"})
    if citations:
        suggestions.append({"action": "open_source", "title": "Открыть руководство",
                            "why": f"стр. {citations[0]['pdf_page']}", "target": "source"})
    suggestions.append({"action": "history", "title": "История проверок",
                        "why": "прошлые сессии", "target": "history"})
    base.update({
        "abstain": False,
        "diagnosis": {
            "lead": f"{verdict['title']}",
            "explain": verdict.get("summary", "") + (" " + verdict["note"] if verdict.get("note") else ""),
            "risk": verdict["risk"],
            "confidence": verdict["ml"].get("confidence") or 0.5,
            "causes": [{"name": verdict["title"],
                        "p": verdict["ml"].get("anomaly_score") or 0.0,
                        "check": True,
                        "kind": "ml",
                        "type": verdict["ml"].get("anomaly_type"),
                        "basis": verdict.get("summary", "")}],
            "causes_kind": "ml",
            "ml_score": verdict["ml"].get("anomaly_score"),
            "ml_confidence": verdict["ml"].get("confidence"),
            "risk_rule": ("Высокий риск: оценка отклонения ≥ 0,70 и уверенность ML ≥ 0,70. "
                          "Средний: оценка ≥ 0,50."),
            "consequence": (f"Риск {risk_word(verdict['risk'])}. Начните с проверок "
                            "в блоке «Что проверить»."),
            "source": "ml",
            "causes_note": "вердикт Mock ML и руководство",
            "confidence_basis": "уверенность ML",
            "untrusted_note": verdict.get("untrusted_note", ""),
        },
        "citations": citations,
        "checklist": checklist,
        "questions": [],
        "facts": _facts(citations),
        "cases": [dict(row) for row in db.rows("SELECT count, title, note FROM cases ORDER BY count DESC LIMIT 3")],
        "suggestions": suggestions,
        "trace": _trace(vehicle, session, verdict, citations, checklist, demo),
    })
    return base


def store(vehicle: dict, session: dict, demo: bool | None = None) -> tuple[str, dict]:
    blocks = verdict_blocks(vehicle, session, demo)
    diagnosis_id = db.new_id("diag")
    db.save_diagnosis(diagnosis_id, f"v6-{session['session_id']}", vehicle["id"], blocks)
    return diagnosis_id, blocks


def fleet_items() -> list[dict]:
    items = []
    for row in db.rows("SELECT * FROM vehicles ORDER BY name"):
        last = latest_session(row["id"])
        item = dict(row)
        item["last_diagnosis"] = None
        item["inspection_request"] = db.pending_inspection_request(row["id"])
        if last:
            status = last["status"]
            lead = ("Значимых отклонений не обнаружено." if status == "normal"
                    else "Сбой проверки: запись непригодна." if status == "check_failed"
                    else (last.get("anomaly_title") or "Отклонение"))
            item["last_diagnosis"] = {
                "id": f"v6-{row['id']}-{last['session_id']}",
                "lead": lead, "risk": v6.risk_of(last), "status": status,
                "session_id": last.get("session_id", ""),
                "anomaly_type": last.get("anomaly_type"),
                "anomaly_title": last.get("anomaly_title"),
                "score": last.get("anomaly_score"),
                "confidence": last.get("confidence"),
                "updated_at": last.get("checked_at"),
            }
        items.append(item)
    return items


def _parse_dt(value) -> dt.datetime | None:
    try:
        parsed = dt.datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def workflow_for(vehicle: dict, session: dict | None) -> dict:
    """Состояние цепочки «проверки → уточнения → заявка → обратная связь».

    Считается по сохранённым данным (диагноз, сообщения, заявки, отзывы), поэтому
    переживает перезагрузку и не зависит от того, что успел накопить браузер.
    """
    empty = {"current": "none", "completed": 0, "required": 0, "steps": [], "status": "none"}
    if not vehicle or not session:
        return empty
    status = session.get("status") or ""
    if status not in ("anomaly", "normal"):
        return {**empty, "status": status}

    vehicle_id = vehicle["id"]
    stored = db.diagnosis_for_session(vehicle_id, session["session_id"])
    blocks = (stored or {}).get("blocks") or {}
    diagnosis_id = (stored or {}).get("id") or ""
    checklist = blocks.get("checklist") or []
    total = len(checklist)
    done = sum(1 for item in checklist if item.get("done") or item.get("result"))
    checks_done = total == 0 or done >= total
    citations = blocks.get("citations") or []

    messages = db.rows(
        "SELECT created_at FROM messages WHERE vehicle_id=? AND role='user'", (vehicle_id,))
    since = _parse_dt(session.get("checked_at"))
    clarify_done = bool(since) and any(
        (stamp := _parse_dt(row.get("created_at"))) and stamp >= since for row in messages)

    # отправленная заявка важнее более позднего черновика
    request = db.one(
        "SELECT id, status, created_at FROM requests WHERE diagnosis_id=?"
        " ORDER BY CASE WHEN status='sent' THEN 0 ELSE 1 END, created_at DESC LIMIT 1",
        (diagnosis_id,)) if diagnosis_id else None
    request_sent = bool(request and request.get("status") == "sent")
    request_draft = bool(request and request.get("status") == "draft")
    feedback = db.one(
        "SELECT id, created_at FROM feedback WHERE diagnosis_id=?"
        " ORDER BY created_at DESC LIMIT 1", (diagnosis_id,)) if diagnosis_id else None
    feedback_done = bool(feedback)

    def step(step_id: str, title: str, state: str, *, reason: str = "",
             note: str = "", optional: bool = False, done_count=None, total_count=None) -> dict:
        row = {"id": step_id, "title": title, "state": state,
               "reason": reason, "note": note, "optional": optional}
        if done_count is not None:
            row["done"] = done_count
        if total_count is not None:
            row["total"] = total_count
        return row

    steps = [step("checks", "Проверки", "done" if checks_done else "active",
                  done_count=done, total_count=total,
                  note="в руководстве нет процедур" if total == 0 else "")]

    if not checks_done:
        steps.append(step("clarify", "Уточнения", "locked",
                          reason=f"сначала завершите проверки: {done} из {total}", optional=True))
    else:
        steps.append(step("clarify", "Уточнения", "done" if clarify_done else "available",
                          optional=True,
                          note="" if clarify_done else "можно пропустить"))

    if status != "anomaly":
        steps.append(step("request", "Заявка", "locked",
                          reason="заявка формируется только по отклонению"))
        steps.append(step("feedback", "Обратная связь", "locked",
                          reason="нет заявки — отзыв не к чему привязать"))
    elif not checks_done:
        steps.append(step("request", "Заявка", "locked",
                          reason=f"сначала завершите проверки: {done} из {total}"))
        steps.append(step("feedback", "Обратная связь", "locked",
                          reason="сначала отправьте заявку"))
    elif request_sent:
        steps.append(step("request", "Заявка", "done",
                          note=request.get("id", "")))
        steps.append(step("feedback", "Обратная связь",
                          "done" if feedback_done else "active",
                          note="" if feedback_done else "после ремонта"))
    elif not diagnosis_id or not citations:
        steps.append(step("request", "Заявка", "blocked",
                          reason="в руководстве нет проверенных ссылок — заявка не сформируется"))
        steps.append(step("feedback", "Обратная связь", "locked",
                          reason="сначала отправьте заявку"))
    else:
        steps.append(step("request", "Заявка", "active",
                          note="черновик уже создан" if request_draft else ""))
        steps.append(step("feedback", "Обратная связь", "locked",
                          reason="сначала отправьте заявку"))

    required_steps = [row for row in steps if not row.get("optional")]
    completed = sum(1 for row in required_steps if row["state"] == "done")
    current = "done"
    for row in required_steps:
        if row["state"] != "done":
            current = row["id"]
            break
    return {"current": current, "completed": completed, "required": len(required_steps),
            "steps": steps, "status": status, "session_id": session["session_id"]}


def vehicle_payload(vehicle_id: str) -> dict | None:
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))
    if not vehicle:
        return None
    vehicle["sessions"] = db.rows(
        "SELECT * FROM sessions WHERE vehicle_id=? ORDER BY checked_at DESC", (vehicle_id,))
    vehicle["documents"] = manual_documents(vehicle)
    vehicle["history"] = []
    vehicle["inspection_request"] = db.pending_inspection_request(vehicle_id)
    vehicle["workflow"] = workflow_for(vehicle, vehicle["sessions"][0] if vehicle["sessions"] else None)
    vehicle["tickets"] = db.rows("SELECT ticket_id, session_id, created_at FROM tickets"
                                 " WHERE vehicle_id=? ORDER BY created_at DESC", (vehicle_id,))
    return vehicle


def documents_for(vehicle_id: str = "") -> list[dict]:
    if vehicle_id:
        vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))
        # неизвестная машина — пусто, а не весь каталог: фильтр не должен «исчезать»
        return manual_documents(vehicle) if vehicle else []
    rows, seen = [], set()
    for chunk in index.chunks:
        if chunk.get("vehicle_id"):
            continue
        if chunk["manual_id"] in seen:
            continue
        seen.add(chunk["manual_id"])
        pages = len({c["pdf_page"] for c in index.chunks if c["manual_id"] == chunk["manual_id"]})
        rows.append({"id": chunk["manual_id"], "source_id": chunk["manual_id"],
                     "title": chunk["title"], "kind": "руководство", "pages": pages,
                     "scope": f"model:{chunk['engine']}", "lang": "RU",
                     "status": "в индексе", "translated": 0, "vehicle_id": ""})
    for row in db.rows("SELECT * FROM documents"):
        rows.append(row)
    return rows


def add_vehicle_document(vehicle_id: str, filename: str, data: bytes) -> dict:
    import pathlib
    vehicle = db.one("SELECT * FROM vehicles WHERE id=?", (vehicle_id,))
    if not vehicle:
        return {"error": "vehicle not found"}
    existing = db.one("SELECT * FROM documents WHERE vehicle_id=? AND title=?", (vehicle_id, filename))
    if existing and existing.get("status") == "в индексе":
        return {"document_id": existing["id"], "source_id": existing["source_id"],
                "pages": existing.get("pages", 0), "chunks": 0,
                "status": "в индексе", "duplicate": True}
    from app.api.ingest import IngestError, _pdf_pages, _text_pages
    suffix = pathlib.Path(filename).suffix.lower()
    if suffix not in (".pdf", ".txt", ".md"):
        raise IngestError("поддерживаются PDF, TXT и MD")
    try:
        pages = _pdf_pages(data) if suffix == ".pdf" else _text_pages(data)
    except Exception as exc:  # noqa: BLE001
        raise IngestError(f"не удалось разобрать файл: {str(exc)[:120]}") from exc
    sample = " ".join(text for _, text in pages)[:4000]
    lang = _guess_lang(sample)
    doc_id = db.new_id("doc")
    source_id = f"{vehicle_id}-{doc_id}"
    target = settings.knowledge_dir / "sources" / vehicle_id
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{doc_id}{suffix or '.txt'}").write_bytes(data)
    import json as _json
    written = 0
    with open(settings.knowledge_dir / "manuals.jsonl", "a", encoding="utf-8") as fh:
        for number, text in pages:
            for position, chunk in enumerate(_chunk_text(text)):
                fh.write(_json.dumps({
                    "chunk_id": f"{source_id}-p{number:03d}-{position:02d}",
                    "manual_id": source_id, "manual": filename,
                    "title": filename, "engines": [vehicle.get("engine", "")],
                    "engine": vehicle.get("engine", ""), "pdf_page": number,
                    "vehicle_id": vehicle_id, "text": chunk, "lang": lang,
                }, ensure_ascii=False) + "\n")
                written += 1
    index.reload()
    db.save_document({"id": doc_id, "vehicle_id": vehicle_id, "source_id": source_id,
                      "title": filename, "kind": suffix.lstrip(".") or "текст",
                      "pages": len(pages), "scope": f"vehicle:{vehicle_id}",
                      "lang": lang, "status": "в индексе" if written else "не распознан"})
    return {"document_id": doc_id, "source_id": source_id, "pages": len(pages),
            "chunks": written, "status": "в индексе" if written else "не распознан"}


def delete_vehicle_document(vehicle_id: str, doc_id: str) -> dict | None:
    row = db.one("SELECT * FROM documents WHERE id=? AND vehicle_id=?", (doc_id, vehicle_id))
    if not row:
        return None
    source_id = row.get("source_id", "")
    path = settings.knowledge_dir / "manuals.jsonl"
    removed = 0
    if path.exists():
        kept, rows = [], 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except Exception:
                kept.append(line)
                continue
            rows += 1
            if chunk.get("vehicle_id") == vehicle_id and chunk.get("manual_id") == source_id:
                removed += 1
                continue
            kept.append(line)
        path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    target = settings.knowledge_dir / "sources" / vehicle_id
    if target.exists():
        for item in target.glob(f"{doc_id}.*"):
            item.unlink(missing_ok=True)
        if not any(target.iterdir()):
            target.rmdir()
    db.execute("DELETE FROM documents WHERE id=? AND vehicle_id=?", (doc_id, vehicle_id))
    index.reload()
    from app.rag import page_images
    page_images.invalidate(source_id)
    return {"deleted": True, "document_id": doc_id, "source_id": source_id,
            "chunks_removed": removed}


def _guess_lang(text: str) -> str:
    """Грубая оценка языка документа: для выбора слоя перевода."""
    sample = text or ""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", sample))
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", sample))
    letters = len(re.findall(r"[A-Za-zА-Яа-яЁё]", sample)) or 1
    if cjk > max(5, letters * 0.2):
        return "ZH"
    if cyrillic / letters >= 0.2:
        return "RU"
    return "EN"


def _chunk_text(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    import re as _re
    text = _re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    parts, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start + size // 2, end)
            if cut > 0:
                end = cut + 1
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        space = text.find(" ", start, start + 40)
        if space > 0:
            start = space + 1  # не начинать фрагмент с середины слова
    return [p for p in parts if p]


def manual_documents(vehicle: dict) -> list[dict]:
    engine = vehicle.get("engine", "")
    docs = []
    seen = set()
    for chunk in index.chunks:
        if chunk.get("vehicle_id"):
            continue
        if chunk["engine"] != engine and engine not in chunk.get("engines", []):
            continue
        if chunk["manual_id"] in seen:
            continue
        seen.add(chunk["manual_id"])
        pages = len({c["pdf_page"] for c in index.chunks if c["manual_id"] == chunk["manual_id"]})
        docs.append({"id": chunk["manual_id"], "source_id": chunk["manual_id"],
                     "title": chunk["title"],
                     "kind": "руководство", "pages": pages, "scope": f"model:{engine}",
                     "lang": "RU", "status": "в индексе", "vehicle_id": "",
                     "translated": 0})
    for row in db.rows("SELECT * FROM documents WHERE vehicle_id=?", (vehicle["id"],)):
        docs.append(row)
    return docs


def source_page(source_id: str, page: int) -> list[dict]:
    if not source_id:
        return []

    def with_scope(chunks: list[dict]) -> list[dict]:
        for chunk in chunks:
            if not chunk.get("scope"):
                chunk["scope"] = (f"vehicle:{chunk['vehicle_id']}" if chunk.get("vehicle_id")
                                  else f"model:{chunk.get('engine', '')}")
        return chunks

    if index.page(source_id, page):
        return with_scope(index.page(source_id, page))
    for chunk in index.chunks:
        if chunk["manual"] == source_id:
            return with_scope(index.page(chunk["manual_id"], page))
    return []


def request_payload_from_blocks(vehicle: dict, blocks: dict) -> dict:
    diagnosis = blocks.get("diagnosis") or {}
    ml_type = None
    session_id = blocks.get("session_id", "")
    session = session_by_id(vehicle["id"], session_id)
    if session and session.get("anomaly_type"):
        ml_type = session["anomaly_type"]
    references = [{"manual": c["source"], "pdf_page": c["pdf_page"]}
                  for c in blocks.get("citations", [])][:5]
    return {
        "vehicle_id": vehicle["id"],
        "session_id": session_id,
        "anomaly_type": ml_type,
        "conclusion": diagnosis.get("lead", "Отклонение"),
        "urgency": {"high": "high", "medium": "medium"}.get(diagnosis.get("risk"), "low"),
        "operations": [c["action"][:160] for c in blocks.get("checklist", [])][:5] or ["Дефектовка"],
        "spare_parts": [],
        "references": references,
    }


def chat_reply(vehicle_id: str, diagnosis_id: str, message: str, demo: bool = False) -> dict:
    session_id = ""
    if diagnosis_id:
        row = db.get_diagnosis(diagnosis_id)
        if row:
            session_id = (row.get("blocks") or {}).get("session_id", "")
    result = orchestrator.run(message, vehicle_id, session_id,
                              use_llm=False if demo else (settings.mode != "demo"))
    return {"reply": {"text": result.get("answer", ""),
                      "source": "agent",
                      "citations": result.get("citations", []),
                      "validation": result.get("validation", {}),
                      "tools": result.get("tools", []),
                      "refused": result.get("refused", False)}}
