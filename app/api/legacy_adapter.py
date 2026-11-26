"""Мост между старым интерфейсом и данными v6.

Старый кокпит продолжает работать, но вердикт, цитаты и заявка берутся из ML и руководств.
"""
from __future__ import annotations

import re

from app.agent import check_writer, orchestrator, v6
from app.core.config import settings
from app.rag.manuals import index
from app.storage import db
from app.api.legacy_vehicle import (
    add_vehicle_document, delete_vehicle_document, documents_for,
    manual_documents, source_page, vehicle_payload, workflow_for,
)

__all__ = [
    "add_vehicle_document", "delete_vehicle_document", "documents_for",
    "manual_documents", "source_page", "vehicle_payload", "workflow_for",
]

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


def _ml_step(vehicle: dict, session: dict, verdict: dict) -> dict:
    ml = verdict.get("ml") or {}
    status = verdict["status"]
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
    return {
        "stage": "ML",
        "title": "Акустическая диагностика",
        "detail": "Mock ML: " + "; ".join(parts) + ".",
        "meaning": meanings.get(status, meanings["anomaly"]),
        "source": f"Mock ML · проверка {session.get('session_id', '')}",
    }


def _rag_verify_steps(vehicle: dict, verdict: dict, citations: list[dict],
                      checklist: list[dict]) -> list[dict]:
    engine = vehicle.get("engine", "")
    unique_pages = {(c["source"], c["pdf_page"]) for c in citations}
    pages = ", ".join(f"{src} стр. {page}" for src, page in list(unique_pages)[:4])
    steps = [{
        "stage": "RAG",
        "title": "Поиск в руководстве двигателя",
        "detail": (f"{engine}: опорных страниц — {len(unique_pages)}"
                   + (f" ({pages})." if pages else ".")),
        "meaning": ("Поиск ограничен руководством этого двигателя. "
                    "Нормативы другой модели в ответ не попадают."),
        "source": "индекс руководств",
    }]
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
    return steps


def _request_text(verdict: dict, citations: list[dict], checklist: list[dict]) -> str:
    if not verdict.get("request_allowed"):
        return "Заявка не формируется для этого статуса."
    if not citations:
        return "Заявка недоступна: нет проверенных источников."
    if not checklist:
        return ("Заявка возможна по результату ML, но проверок в руководстве "
                "не найдено — потребуется дефектовка.")
    return "Заявка разрешена: есть проверки и источники."


def _anomaly_verdict_step(verdict: dict, citations: list[dict], checklist: list[dict]) -> dict:
    ml = verdict.get("ml") or {}
    score_text = (f"{ml.get('anomaly_score'):.2f}".replace(".", ",")
                  if ml.get("anomaly_score") is not None else "—")
    conf_text = (f"{round(ml['confidence'] * 100)}%"
                 if ml.get("confidence") is not None else "—")
    return {
        "stage": "VERDICT",
        "title": "Вердикт и заявка",
        "detail": (f"Риск {risk_word(verdict.get('risk', 'low'))}: оценка отклонения "
                   f"{score_text}, уверенность ML {conf_text}. "
                   "Высокий риск — оценка ≥ 0,70 и уверенность ≥ 0,70. "
                   + _request_text(verdict, citations, checklist)),
        "meaning": ("Вердикт собирается из результата ML и проверок руководства. "
                    "Заявка создаётся только при отклонении и только при наличии источников."),
        "source": "правила агента",
    }


def _simple_verdict_step(verdict: dict) -> dict:
    ml = verdict.get("ml") or {}
    if verdict["status"] == "normal":
        return {
            "stage": "VERDICT", "title": "Вердикт",
            "detail": "Отклонений не выявлено. Заявка не требуется, процедуры ремонта не ищутся.",
            "meaning": "При норме агенту нечего проверять по руководству: это не дефект.",
            "source": "правила агента",
        }
    return {
        "stage": "VERDICT", "title": "Вердикт",
        "detail": (f"Качество сигнала {QUALITY_RU.get(ml.get('signal_quality'), ml.get('signal_quality') or '—')}. "
                   "Заключение не формируется, заявка не создаётся."),
        "meaning": ("Сбой проверки — это не дефект двигателя, а непригодная запись. "
                    "Нужна повторная проверка."),
        "source": "правила агента",
    }


def _trace(vehicle: dict, session: dict, verdict: dict, citations: list[dict],
           checklist: list[dict], demo: bool = False) -> list[dict]:
    """Пошаговая трассировка: что сделал каждый этап и что это значит для механика."""
    steps = [_ml_step(vehicle, session, verdict)]
    if verdict["status"] == "anomaly":
        steps += _rag_verify_steps(vehicle, verdict, citations, checklist)
        steps.append(_anomaly_verdict_step(verdict, citations, checklist))
    else:
        steps.append(_simple_verdict_step(verdict))
    if demo:
        steps.append({
            "stage": "DEMO", "title": "Демо-режим",
            "detail": "Ответ собран из записанной проверки. Модель не вызывалась, стоимость 0 ₽.",
            "meaning": "Демо показывает тот же вердикт без сети и расхода лимитов.",
            "source": "фикстура",
        })
    return steps


def _base_blocks(vehicle: dict, session: dict, demo: bool) -> dict:
    return {
        "request_id": f"v6-{vehicle['id']}-{session['session_id']}",
        "model": vehicle.get("engine", ""),
        "session_id": session["session_id"],
        "demo": demo,
        "inspection": {"vehicle_id": vehicle["id"], "features": {}, "flags": []},
        "cost": {"rub": 0.0},
    }


def _normal_blocks(base: dict, vehicle: dict, session: dict, verdict: dict, demo: bool) -> dict:
    base.update({
        "abstain": False,
        "diagnosis": {
            "lead": "Значимых отклонений не обнаружено.",
            "explain": verdict["ml"].get("description", ""),
            "risk": "low", "confidence": verdict["ml"].get("confidence") or 0.5,
            "causes": [{"name": "Отклонений не выявлено", "p": 1.0, "check": False,
                        "basis": "Акустическая картина соответствует исправному двигателю."}],
            "consequence": "Можно продолжать эксплуатацию, плановое ТО по регламенту.",
            "source": "ml", "causes_note": "вердикт Mock ML",
            "confidence_basis": "результат ML",
            "untrusted_note": verdict.get("untrusted_note", ""),
        },
        "citations": [], "checklist": [], "questions": [], "facts": [], "cases": [],
        "suggestions": [{"action": "open_act", "title": "История проверок машины",
                         "why": "прошлые сессии", "target": "history"}],
        "trace": _trace(vehicle, session, verdict, [], [], demo),
    })
    return base


def _failed_blocks(base: dict, vehicle: dict, session: dict, verdict: dict, demo: bool) -> dict:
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


def _citation_items(verdict: dict, mapping: dict[str, str]) -> list[dict]:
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
    return citations


def _checklist_items(vehicle: dict, verdict: dict, mapping: dict[str, str],
                     citations: list[dict]) -> list[dict]:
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
            page_facts[key] = list(dict.fromkeys(values))[:4]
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
            "action": action, "full": full_text, "detail": context, "norm": "",
            "numbers": page_facts[key], "source": designation,
            "scope": "vehicle" if check.get("vehicle_id") else "model",
            "source_id": check.get("manual_id") or source_id, "page": page,
            "citation_id": citation_by_page.get(page), "minutes": 10,
            "verified": check.get("numbers_verified"), "ocr": bool(check.get("ocr")),
        })
    if checklist:
        checklist = check_writer.rewrite(vehicle, verdict, checklist)
    return checklist


def _suggestions_for(verdict: dict, citations: list[dict]) -> list[dict]:
    suggestions = []
    if verdict.get("request_allowed"):
        suggestions.append({"action": "create_request", "title": "Сформировать заявку",
                            "why": "по проверкам из руководства", "target": "request"})
    if citations:
        suggestions.append({"action": "open_source", "title": "Открыть руководство",
                            "why": f"стр. {citations[0]['pdf_page']}", "target": "source"})
    suggestions.append({"action": "history", "title": "История проверок",
                        "why": "прошлые сессии", "target": "history"})
    return suggestions


def _anomaly_blocks(base: dict, vehicle: dict, session: dict, verdict: dict,
                    demo: bool) -> dict:
    mapping = manual_map()
    citations = _citation_items(verdict, mapping)
    checklist = _checklist_items(vehicle, verdict, mapping, citations)
    base.update({
        "abstain": False,
        "diagnosis": {
            "lead": f"{verdict['title']}",
            "explain": verdict.get("summary", "") + (" " + verdict["note"] if verdict.get("note") else ""),
            "risk": verdict["risk"],
            "confidence": verdict["ml"].get("confidence") or 0.5,
            "causes": [{"name": verdict["title"],
                        "p": verdict["ml"].get("anomaly_score") or 0.0,
                        "check": True, "kind": "ml",
                        "type": verdict["ml"].get("anomaly_type"),
                        "basis": verdict.get("summary", "")}],
            "causes_kind": "ml",
            "ml_score": verdict["ml"].get("anomaly_score"),
            "ml_confidence": verdict["ml"].get("confidence"),
            "risk_rule": ("Высокий риск: оценка отклонения ≥ 0,70 и уверенность ML ≥ 0,70. "
                          "Средний: оценка ≥ 0,50."),
            "consequence": (f"Риск {risk_word(verdict['risk'])}. Начните с проверок "
                            "в блоке «Что проверить»."),
            "source": "ml", "causes_note": "вердикт Mock ML и руководство",
            "confidence_basis": "уверенность ML",
            "untrusted_note": verdict.get("untrusted_note", ""),
        },
        "citations": citations,
        "checklist": checklist,
        "questions": [],
        "facts": _facts(citations),
        "cases": [dict(row) for row in db.rows(
            "SELECT count, title, note FROM cases ORDER BY count DESC LIMIT 3")],
        "suggestions": _suggestions_for(verdict, citations),
        "trace": _trace(vehicle, session, verdict, citations, checklist, demo),
    })
    return base


def verdict_blocks(vehicle: dict, session: dict, demo: bool | None = None) -> dict:
    verdict = v6.build_verdict(vehicle, session)
    status = verdict["status"]
    demo = settings.mode == "demo" if demo is None else demo
    base = _base_blocks(vehicle, session, demo)
    if status == "normal":
        return _normal_blocks(base, vehicle, session, verdict, demo)
    if status == "check_failed":
        return _failed_blocks(base, vehicle, session, verdict, demo)
    return _anomaly_blocks(base, vehicle, session, verdict, demo)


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


def request_payload_from_blocks(vehicle: dict, blocks: dict) -> dict:
    """Тело заявки в ТОиР по проверенным ссылкам диагноза."""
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
    """Ответ агента по машине; citations и validation идут в UI."""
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

