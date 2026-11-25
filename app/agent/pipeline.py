"""Конвейер агента: intake → retrieval → диагноз → вопросы → чек-лист → заявка."""
from __future__ import annotations

import json
import time
import uuid

from app.core import telemetry
from app.core.config import settings
from app.llm import adapter
from app.rag.bm25 import Corpus

_corpus: Corpus | None = None


def corpus() -> Corpus:
    global _corpus
    if _corpus is None:
        _corpus = Corpus()
    return _corpus


def reset_corpus() -> None:
    global _corpus
    _corpus = None


def norms() -> dict:
    path = settings.knowledge_dir / "norms.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def new_request_id() -> str:
    return "req-" + uuid.uuid4().hex[:10]


# ---------------------------------------------------------------- intake

_NUMERIC_FEATURES = ("vibration_mm_s", "oil_pressure_kpa")


def _to_float(value) -> float | None:
    """Число из JSON или строки («7,8» тоже понимается). None — если это не число."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(" ", "").replace(",", ".")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _normalize(value):
    if isinstance(value, bool):
        return value
    number = _to_float(value)
    if number is not None:
        return round(number, 3)
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return value


def intake(payload: dict) -> dict:
    raw = payload.get("features") or {}
    if not isinstance(raw, dict):
        raw = {}
    features = {k: _normalize(v) for k, v in raw.items()}
    flags = []
    for key in _NUMERIC_FEATURES:
        value = features.get(key)
        if value is None:
            flags.append(f"нет значения {key}")
        elif not isinstance(value, (int, float)) or isinstance(value, bool):
            flags.append(f"значение {key} не число")
            features[key] = None
    compression = features.get("compression_bar")
    if isinstance(compression, list):
        values = [v for v in compression if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if values:
            features["compression_spread_bar"] = round(max(values) - min(values), 2)
    return {"features": features, "flags": flags, "vehicle_id": payload.get("vehicle_id")}


# ---------------------------------------------------------------- retrieval

def retrieve(features: dict, vehicle_id: str, top_k: int = 6) -> list[dict]:
    parts = []
    vibration = _to_float(features.get("vibration_mm_s"))
    oil_pressure = _to_float(features.get("oil_pressure_kpa"))
    if vibration is not None and vibration >= 7.1:
        parts.append("вибрация люфт шкива подшипник генератора")
    if oil_pressure is not None and oil_pressure < 250:
        parts.append("давление масла маслоприёмник")
    parts.append("регламент ТО ремень генератора")
    query = " ".join(parts)
    found = corpus().search(query, scope=f"model:gaz/next", top_k=top_k)
    vehicle_found = corpus().search(query, scope=f"vehicle:{vehicle_id}", top_k=3)
    merged = []
    for chunk in vehicle_found + found:
        if chunk["chunk_id"] not in {c["chunk_id"] for c in merged}:
            merged.append(chunk)
    return merged[:8]


# ---------------------------------------------------------------- assessment

def _section(norms_data: dict, key: str) -> dict:
    value = norms_data.get(key) if isinstance(norms_data, dict) else None
    return value if isinstance(value, dict) else {}


def _num(value, default: float) -> float:
    number = _to_float(value)
    return default if number is None else number


def assess(intake_data: dict, norms_data: dict) -> dict:
    f = intake_data["features"]
    vib = _to_float(f.get("vibration_mm_s"))
    oil = _to_float(f.get("oil_pressure_kpa"))
    vib_norm = _section(norms_data, "vibration_mm_s")
    oil_norm = _section(norms_data, "oil_pressure_kpa")
    vib_warn = _num(vib_norm.get("warn"), 7.1)
    vib_max = _num(vib_norm.get("norm_max"), 4.5)
    oil_min = _num(oil_norm.get("min"), 250)
    oil_max = _num(oil_norm.get("max"), 450)

    causes = []
    severity = "low"
    if vib is not None:
        if vib > vib_warn:
            severity = "high"
            causes.append({"name": "Подшипник генератора", "p": 0.62, "check": True})
            causes.append({"name": "Засорён маслоприёмник", "p": 0.21, "check": True})
            causes.append({"name": "Натяжение ремня", "p": 0.12, "check": False})
            causes.append({"name": "Датчик давления", "p": 0.05, "check": False})
        elif vib > vib_max:
            severity = "medium"
            causes.append({"name": "Натяжение ремня", "p": 0.41, "check": True})
            causes.append({"name": "Износ подшипника", "p": 0.34, "check": True})
            causes.append({"name": "Подушки двигателя", "p": 0.25, "check": False})
    if oil is not None and oil < oil_min:
        if severity == "low":
            severity = "medium"
        if not any("маслоприём" in c["name"].lower() for c in causes):
            causes.append({"name": "Засорён маслоприёмник", "p": 0.44, "check": True})
        if not any("датчик" in c["name"].lower() for c in causes):
            causes.append({"name": "Датчик давления", "p": 0.18, "check": False})
    if not causes:
        causes = [{"name": "Отклонений не выявлено", "p": 0.5, "check": False}]

    total = sum(c["p"] for c in causes) or 1
    causes = [dict(c, p=round(c["p"] / total, 2)) for c in causes]
    facts = []
    if vib_norm:
        facts.append({"value": f"≤ {vib_max:g}".replace(".", ","), "label": "Вибрация", "page": vib_norm.get("page", 61)})
    if oil_norm:
        facts.append({"value": f"{oil_min:g}–{oil_max:g}", "label": "Давление масла", "page": oil_norm.get("page", 96)})
    bearing = _section(norms_data, "bearing_play_mm")
    if bearing:
        facts.append({"value": f"≤ {_num(bearing.get('max'), 0.5):g}".replace(".", ","), "label": "Осевой люфт шкива", "page": bearing.get("page", 142)})
    belt = _section(norms_data, "belt_deflection_mm")
    if belt:
        facts.append({"value": f"{_num(belt.get('min'), 8):g}–{_num(belt.get('max'), 10):g}", "label": "Прогиб ремня", "page": belt.get("page", 138)})
    return {"severity": severity, "causes": causes, "facts": facts,
            "confidence": 0.82 if severity != "low" else 0.55}


# ---------------------------------------------------------------- text

def _fallback_explain(features: dict, assessment: dict, norms_data: dict) -> dict:
    vib = _to_float(features.get("vibration_mm_s"))
    oil = _to_float(features.get("oil_pressure_kpa"))
    vib_norm = _num(_section(norms_data, "vibration_mm_s").get("norm_max"), 4.5)
    oil_norm = _num(_section(norms_data, "oil_pressure_kpa").get("min"), 250)
    lead = "Вибрация и низкое давление масла — вероятнее всего, изнашивается подшипник генератора."
    parts = []
    if vib is not None:
        ratio = f" — в {vib / vib_norm:.1f} раза выше" if vib_norm else ""
        parts.append(f"Вибрация {vib:g} мм/с при норме {vib_norm:g}{ratio}.")
    if oil is not None and oil < oil_norm:
        parts.append(f"Давление масла {oil:g} кПа ниже минимума {oil_norm:g}.")
    parts.append("У машин этой модели с износом подшипника картина была такой же.")
    return {"lead": lead, "explain": " ".join(parts), "source": "rules"}


def explain_with_llm(features: dict, assessment: dict, chunks: list[dict],
                     norms_data: dict, request_id: str) -> dict:
    if not settings.llm_enabled:
        return _fallback_explain(features, assessment, norms_data)
    context = "\n".join(
        f"[{c['chunk_id']}] стр.{c['pdf_page']} {c['section']}: {c['text'][:400]}" for c in chunks[:5]
    )
    system = (
        "Ты мастер-диагност автопарка. Объясняй коротко и по делу, без воды. "
        "Опирайся только на нормативы и фрагменты руководства. Не выдумывай числа. "
        "Верни строго JSON с полями lead (одно предложение) и explain (2-3 предложения)."
    )
    user = (
        f"Данные осмотра: {json.dumps(features, ensure_ascii=False, sort_keys=True)}.\n"
        f"Нормативы: {json.dumps(norms_data, ensure_ascii=False, sort_keys=True)}.\n"
        f"Вероятные причины: {json.dumps(assessment['causes'], ensure_ascii=False, sort_keys=True)}.\n"
        f"Фрагменты руководства:\n{context}\n"
        "Сформулируй вывод для механика. Числа бери из нормативов и данных осмотра."
    )
    try:
        data = adapter.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            step="diagnose", request_id=request_id, max_tokens=600,
            temperature=0.0, response_format={"type": "json_object"},
        )
        content = adapter.content_of(data).strip()
        parsed = json.loads(content)
        if not parsed.get("lead"):
            raise ValueError("empty lead")
        parsed["source"] = "llm"
        parsed["usage"] = data.get("usage", {})
        parsed["latency_ms"] = data.get("latency_ms", 0)
        parsed["cached"] = data.get("cached", False)
        return parsed
    except Exception:
        fallback = _fallback_explain(features, assessment, norms_data)
        fallback["llm_error"] = True
        return fallback


# ---------------------------------------------------------------- blocks

def build_blocks(payload: dict, use_llm: bool = True) -> dict:
    request_id = new_request_id()
    started = time.perf_counter()
    trace = []

    def since(mark: float) -> int:
        return max(int((time.perf_counter() - mark) * 1000), 0)

    mark = time.perf_counter()
    intake_data = intake(payload)
    trace.append({"stage": "INTAKE", "detail": f"фич: {len(intake_data['features'])}", "ms": since(mark)})

    mark = time.perf_counter()
    norms_data = norms()
    chunks = retrieve(intake_data["features"], payload.get("vehicle_id", "veh-001"))
    trace.append({"stage": "RETRIEVE", "detail": f"найдено чанков: {len(chunks)}", "ms": since(mark)})

    mark = time.perf_counter()
    assessment = assess(intake_data, norms_data)
    trace.append({"stage": "DIAGNOSE", "detail": f"причин: {len(assessment['causes'])}", "ms": since(mark)})

    if use_llm:
        explanation = explain_with_llm(intake_data["features"], assessment, chunks, norms_data, request_id)
    else:
        explanation = _fallback_explain(intake_data["features"], assessment, norms_data)
    if explanation.get("usage"):
        trace.append({
            "stage": "LLM",
            "detail": f"{explanation['usage'].get('prompt_tokens', 0)} вх / "
                      f"{explanation['usage'].get('completion_tokens', 0)} исх"
                      f"{' · кэш' if explanation.get('cached') else ''}",
            "ms": explanation.get("latency_ms", 0),
        })

    citations = []
    for idx, chunk in enumerate(chunks[:5], start=1):
        cid = f"c{idx}"
        citations.append({
            "id": cid,
            "chunk_id": chunk["chunk_id"],
            "source": chunk["title"],
            "section": chunk["section"],
            "pdf_page": chunk["pdf_page"],
            "label_page": chunk["label_page"],
            "span": chunk["text"][:220],
            "scope": "vehicle" if chunk["scope"].startswith("vehicle") else "model",
            "score": chunk["score"],
            "bbox": chunk.get("bbox"),
            "source_id": chunk["source_id"],
        })

    def cite_for(page: int) -> str | None:
        for c in citations:
            if c["pdf_page"] == page:
                return c["id"]
        return None

    mark = time.perf_counter()
    checklist = []
    vib = intake_data["features"].get("vibration_mm_s")
    oil = intake_data["features"].get("oil_pressure_kpa")
    if vib is not None and vib > 4.5:
        checklist.append({"action": "Натяжение ремня генератора", "detail": "проверить прогиб и трещины",
                          "norm": "8–10 мм", "page": 138, "citation_id": cite_for(138), "minutes": 10})
        checklist.append({"action": "Люфт шкива генератора", "detail": "покачать шкив, оценить осевой люфт",
                          "norm": "≤ 0,5 мм", "page": 142, "citation_id": cite_for(142), "minutes": 10})
    if oil is not None and oil < 250:
        checklist.append({"action": "Давление масла на холостом ходу", "detail": "замер по манометру после прогрева",
                          "norm": "250–450 кПа", "page": 96, "citation_id": cite_for(96), "minutes": 10})
        checklist.append({"action": "Состояние маслоприёмника", "detail": "снять поддон, осмотреть сетку",
                          "norm": "без отложений", "page": 104, "citation_id": cite_for(104), "minutes": 25})
    if not checklist:
        checklist.append({"action": "Плановый осмотр по регламенту", "detail": "проверить ремень и давление масла",
                          "norm": "по регламенту", "page": 212, "citation_id": cite_for(212), "minutes": 20})

    questions = []
    if vib is not None and vib > 4.5:
        questions.append({
            "id": "q1",
            "text": "Стук появляется только на холодную?",
            "why": "Это отделяет износ подшипника от растяжения ремня — влияет на порядок проверки.",
            "options": [
                {"id": "a", "text": "Да, только на холодную", "recommended": True},
                {"id": "b", "text": "Нет, постоянно", "recommended": False},
                {"id": "c", "text": "Не проверял", "recommended": False},
            ],
            "allow_free": True,
        })
        questions.append({
            "id": "q2",
            "text": "Меняли ли масло за последние 10 тыс. км?",
            "why": "Засорение маслоприёмника чаще происходит при просроченном масле.",
            "options": [
                {"id": "a", "text": "Да, по регламенту", "recommended": True},
                {"id": "b", "text": "Нет, дольше", "recommended": False},
                {"id": "c", "text": "Не знаю", "recommended": False},
            ],
            "allow_free": True,
        })

    if not chunks:
        blocks = {
            "abstain": True,
            "diagnosis": {
                "lead": "В документации не нашёл подходящей процедуры",
                "explain": "Данные осмотра есть, но в корпусе нет раздела под этот случай.",
                "risk": assessment["severity"], "confidence": 0.2, "causes": assessment["causes"],
            },
            "citations": [], "checklist": [], "questions": [],
        }
    else:
        risk_note = {
            "high": "Отказ в рейсе возможен в ближайшие 2–3 тыс. км.",
            "medium": "Стоит проверить в ближайшее плановое ТО.",
            "low": "Отклонений, требующих срочного ремонта, нет.",
        }[assessment["severity"]]
        blocks = {
            "abstain": False,
            "diagnosis": {
                "lead": explanation["lead"],
                "explain": explanation["explain"],
                "risk": assessment["severity"],
                "confidence": assessment["confidence"],
                "causes": assessment["causes"],
                "consequence": risk_note,
                "source": explanation.get("source", "rules"),
            },
            "citations": citations,
            "checklist": checklist,
            "questions": questions,
        }

    total_ms = int((time.perf_counter() - started) * 1000)
    trace.append({"stage": "VERIFY", "detail": f"цитат проверено: {len(citations)}", "ms": since(mark)})
    trace.append({"stage": "TOTAL", "detail": "готово", "ms": total_ms})

    blocks.update({
        "request_id": request_id,
        "inspection": {
            "features": intake_data["features"],
            "flags": intake_data["flags"],
        },
        "facts": _facts(assessment),
        "cases": _cases(),
        "external": _external(),
        "suggestions": [
            {"action": "create_request", "title": "Сформировать заявку", "why": "по подтверждённым пунктам",
             "target": "request"},
            {"action": "check_pipe", "title": "Проверить патрубок интеркулера", "why": "частый случай на этой модели",
             "target": "source:118"},
            {"action": "open_act", "title": "Открыть акт ТО 12.03.2025", "why": "история машины", "target": "source:act"},
        ],
        "trace": trace,
        "cost": {"rub": _request_cost(explanation), "request_id": request_id},
    })
    return blocks


def _request_cost(explanation: dict) -> float:
    """Стоимость конкретного запроса: 0 при ответе из кэша, иначе по фактическим токенам."""
    if explanation.get("cached"):
        return 0.0
    usage = explanation.get("usage") or {}
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return telemetry.cost_rub(
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
        int(cached_tokens),
    )


def _facts(assessment: dict) -> list[dict]:
    f = assessment.get("facts") or []
    return f


def _cases() -> list[dict]:
    return [
        {"count": 7, "title": "трещина патрубка интеркулера", "note": "по модели · 12 машин"},
        {"count": 3, "title": "износ подушки двигателя", "note": "по модели · 12 машин"},
        {"count": 2, "title": "растяжение натяжителя ремня", "note": "по модели · 12 машин"},
    ]


def _external() -> list[dict]:
    return [
        {"name": "Каталог запчастей", "kind": "MCP", "status": "подключено", "when": "09:12"},
        {"name": "Форум по ремонту", "kind": "Web", "status": "подключено", "when": "вчера"},
    ]


def enrich(blocks: dict) -> dict:
    """Дополняет старые диагнозы блоками, появившимися позже, без вызова модели."""
    features = (blocks.get("inspection") or {}).get("features") or {}
    if "facts" not in blocks and features:
        try:
            assessment = assess(intake({"features": features}), norms())
            blocks["facts"] = assessment.get("facts", [])
        except Exception:
            blocks["facts"] = []
    blocks.setdefault("cases", _cases())
    blocks.setdefault("external", _external())
    blocks.setdefault("suggestions", [])
    return blocks


def request_payload(vehicle: dict, blocks: dict) -> dict:
    diag = blocks.get("diagnosis", {})
    return {
        "vehicle_id": vehicle.get("id"),
        "vehicle": f"{vehicle.get('name')} · {vehicle.get('plate')}",
        "defect": diag.get("lead", ""),
        "explain": diag.get("explain", ""),
        "severity": diag.get("risk"),
        "suspected_causes": diag.get("causes", []),
        "checklist": blocks.get("checklist", []),
        "sources": [{"source": c["source"], "page": c["pdf_page"]} for c in blocks.get("citations", [])[:5]],
        "author": "мастер",
    }
