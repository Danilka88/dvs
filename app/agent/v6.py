"""Агент по ТЗ НейроДВС v6: вердикт по ML, RAG по руководству двигателя, заявка."""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from app.core.config import settings
from app.llm import adapter
from app.rag.manuals import index

FAULT_QUERIES = {
    "F01": "клапанный механизм зазоры клапанов регулировка",
    "F02": "давление масла масляный насос вкладыши",
    "F03": "перегрев охлаждающая жидкость температура",
    "F04": "ремень привод агрегатов натяжение",
    "F05": "генератор подшипник ремень",
    "F06": "сцепление выжимной подшипник",
    "F07": "коробка передач подшипник шестерни",
    "F08": "топливоподача форсунки тнвд дымный выхлоп",
    "F09": "турбокомпрессор наддув давление",
    "F10": "компрессор пневмотормозов насос гура",
    "F11": "рециркуляция отработавших газов клапан egr",
    "F12": "зажигание свечи трамблёр",
    "F13": "подача бензина бензонасос карбюратор",
    "F14": "цепь грм гидронатяжитель",
}

NUM = re.compile(r"\d+[.,]?\d*")


def mock_url(path: str) -> str:
    return settings.mock_ml_url.rstrip("/") + path


def call_ml(vehicle_id: str, session_id: str) -> dict:
    with httpx.Client(timeout=15.0) as client:
        response = client.post(f"{settings.mock_ml_url.rstrip('/')}/diagnose",
                               json={"vehicle_id": vehicle_id, "session_id": session_id})
    if response.status_code != 200:
        raise RuntimeError(f"ML {response.status_code}: {response.text[:200]}")
    return response.json()


def risk_of(result: dict) -> str:
    if result.get("status") != "anomaly":
        return "low"
    score = result.get("anomaly_score") or 0
    confidence = result.get("confidence") or 0
    if score >= 0.7 and confidence >= 0.7:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def search_evidence(engine: str, result: dict, top_k: int = 8) -> list[dict]:
    fault = result.get("anomaly_type") or ""
    query = " ".join(filter(None, [
        FAULT_QUERIES.get(fault, ""),
        result.get("anomaly_title") or "",
        result.get("description") or "",
    ]))
    return index.search(engine, query, top_k=top_k)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


BAD = ("рисунок", "таблица", "перевод единиц", "оглавление", "содержание",
       "предисловие", "библиограф", "рис.", "стр.", "сокращения", "принятые в тексте",
       "настоящее руководство", "общие сведения")
MARKERS = ("провер", "замер", "момент", "зазор", "давлен", "регулир", "осмотр",
           "не допуска", "должен", "норма")


def _score_sentence(sentence: str, keywords: set[str]) -> int:
    low = sentence.lower()
    if any(bad in low for bad in BAD):
        return -10
    fault_hits = sum(1 for word in keywords if word and word in low)
    if fault_hits == 0:
        return -10
    score = 0
    score += 2 * sum(1 for marker in MARKERS if marker in low)
    score += 2 * fault_hits
    if any(ch.isdigit() for ch in sentence):
        score += 1
    if 40 <= len(sentence) <= 320:
        score += 1
    return score


def pick_checks(evidence: list[dict], keywords: set[str] | None = None, limit: int = 5) -> list[dict]:
    keywords = keywords or set()
    scored = []
    for chunk in evidence:
        for sentence in _sentences(chunk["text"]):
            score = _score_sentence(sentence, keywords)
            if score >= 3:
                scored.append((score, sentence, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    result, seen = [], set()
    for score, sentence, chunk in scored:
        key = sentence[:60].lower()
        if key in seen:
            continue
        seen.add(key)
        result.append({"text": sentence, "manual": chunk["manual"],
                       "page": chunk["pdf_page"], "relevance": score})
        if len(result) >= limit:
            break
    return result


def pick_works(evidence: list[dict], limit: int = 4) -> list[str]:
    markers = ("замен", "ремонт", "разборк", "снят", "установ", "промыв", "проточ", "очист")
    works = []
    for chunk in evidence:
        for sentence in _sentences(chunk["text"]):
            low = sentence.lower()
            if any(bad in low for bad in BAD):
                continue
            if any(marker in low for marker in markers) and 30 <= len(sentence) <= 200:
                trimmed = sentence[:180].strip()
                if trimmed not in works:
                    works.append(trimmed)
                    break
        if len(works) >= limit:
            break
    return works


def verify_numbers(checks: list[dict]) -> list[dict]:
    """Каждое число из проверки должно встречаться на указанной странице."""
    verified = []
    for item in checks:
        pages = index.page(item["manual"] and _manual_id(item["manual"]), item["page"])
        text = " ".join(p["text"] for p in pages) if pages else ""
        numbers = NUM.findall(item["text"])
        ok = all(n.replace(",", ".") in text.replace(",", ".") or n in text for n in numbers) if numbers else True
        verified.append({**item, "numbers_verified": ok})
    return verified


def _manual_id(designation: str) -> str:
    for chunk in index.chunks:
        if chunk["manual"] == designation:
            return chunk["manual_id"]
    return ""


def build_verdict(vehicle: dict, session: dict) -> dict:
    result = call_ml(vehicle["id"], session["session_id"])
    status = result["status"]
    base = {
        "vehicle": {"id": vehicle["id"], "name": vehicle["name"], "plate": vehicle["plate"],
                    "engine": vehicle.get("engine", ""), "garage": vehicle.get("garage_no", "")},
        "session_id": session["session_id"],
        "status": status,
        "ml": result,
    }
    if status == "normal":
        base.update({"risk": "low", "title": "Норма", "summary": "Значимых отклонений не обнаружено.",
                     "citations": [], "checks": [], "works": [], "request_allowed": False})
        return base
    if status == "check_failed":
        base.update({"risk": "low", "title": "Сбой проверки",
                     "summary": "Запись непригодна для анализа. Заключение о двигателе не формируется — "
                                "повторите запись на холостом ходу.",
                     "citations": [], "checks": [], "works": [], "request_allowed": False})
        return base

    engine = vehicle.get("engine", "")
    evidence = search_evidence(engine, result)
    keywords = set()
    for text in (result.get("anomaly_title") or "", result.get("description") or ""):
        keywords.update(w for w in re.findall(r"[а-яёa-z]{4,}", text.lower()))
    checks = verify_numbers(pick_checks(evidence, keywords))
    citations = [
        {"manual": c["manual"], "title": c["title"], "page": c["pdf_page"],
         "span": c["text"][:240], "score": c["score"]}
        for c in evidence[:4]
    ]
    if not checks:
        base_note = ("В руководстве не найдено пошаговых указаний для этого типа отклонения. "
                     "Рекомендуется дефектовка.")
    else:
        base_note = ""
    base.update({
        "note": base_note,
        "risk": risk_of(result),
        "title": result.get("anomaly_title") or "Отклонение",
        "summary": result.get("description") or "",
        "citations": citations,
        "checks": checks,
        "works": pick_works(evidence),
        "request_allowed": True,
        "engine": engine,
    })
    return base


def answer_question(vehicle: dict, result: dict | None, message: str) -> dict:
    engine = vehicle.get("engine", "")
    query = message
    if result and result.get("anomaly_title"):
        query = f"{result['anomaly_title']} {message}"
    evidence = index.search(engine, query, top_k=8)
    keywords = {w for w in re.findall(r"[а-яёa-z]{4,}", (message + " " + (result or {}).get("anomaly_title", "")).lower())}
    scored: list[tuple[int, str, dict]] = []
    for chunk in evidence:
        for sentence in _sentences(chunk["text"]):
            score = _score_sentence(sentence, keywords)
            if score >= 3:
                scored.append((score, sentence, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return {"answer": "В руководстве по этому двигателю подходящего раздела не нашёл. "
                          "Рекомендую дефектовку у профильного специалиста.",
                "citations": [], "refused": True}
    top = scored[:2]
    answer = " ".join(sentence for _, sentence, _ in top)[:700]
    citations = []
    for _, _, chunk in top:
        item = {"manual": chunk["manual"], "title": chunk["title"], "page": chunk["pdf_page"],
                "span": chunk["text"][:220]}
        if item not in citations:
            citations.append(item)
    return {"answer": answer, "citations": citations, "refused": False}


def ticket_payload(vehicle: dict, session: dict, verdict: dict, conclusion: str = "") -> dict:
    urgency = {"high": "high", "medium": "medium", "low": "low"}[verdict.get("risk", "low")]
    operations = [c["text"][:160] for c in verdict.get("checks", [])][:5] or ["Дефектовка двигателя"]
    references = [{"manual": c["manual"], "pdf_page": c["page"]}
                  for c in verdict.get("citations", [])][:5]
    if not references:
        references = [{"manual": "Руководство по ремонту", "pdf_page": 1}]
    return {
        "vehicle_id": vehicle["id"],
        "session_id": session["session_id"],
        "anomaly_type": verdict["ml"]["anomaly_type"],
        "conclusion": conclusion or verdict.get("summary") or verdict.get("title") or "Отклонение",
        "urgency": urgency,
        "operations": operations,
        "spare_parts": [],
        "references": references,
    }


def send_ticket(payload: dict) -> dict:
    with httpx.Client(timeout=15.0) as client:
        response = client.post(f"{settings.mock_toir_url.rstrip('/')}/tickets", json=payload)
    if response.status_code not in (200, 201):
        raise RuntimeError(f"TOiR {response.status_code}: {response.text[:200]}")
    return response.json()
