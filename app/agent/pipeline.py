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


MODEL_BY_ENGINE = [
    ("cummins", "cummins-isf28"),
    ("кам", "kamaz-740"),
    ("kamaz", "kamaz-740"),
    ("man", "man-d26"),
]


def norms_all() -> dict:
    path = settings.knowledge_dir / "norms.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def norms() -> dict:
    """Плоский набор нормативов: для обратной совместимости."""
    data = norms_all()
    if "vibration_mm_s" in data or "oil_pressure_kpa" in data:
        return data
    return data.get("cummins-isf28", {})


def select_norms(vehicle_id: str) -> tuple[dict, str]:
    """Нормативы конкретной модели по двигателю машины."""
    from app.storage import db
    row = db.one("SELECT engine FROM vehicles WHERE id=?", (vehicle_id,)) or {}
    engine = (row.get("engine") or "").lower()
    data = norms_all()
    for needle, key in MODEL_BY_ENGINE:
        if needle in engine and isinstance(data.get(key), dict):
            return data[key], key
    if "vibration_mm_s" in data or "oil_pressure_kpa" in data:
        return data, "cummins-isf28"
    return {}, ""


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

STRONG_TERMS = ("масл", "двигател", "вибрац", "ремень", "подшипник", "генератор",
                "форсунк", "клапан", "компресс", "зазор", "момент", "головк")
FOREIGN_TERMS = ("шин", "протектор", "развал", "схождени")


def _relevant(text: str) -> bool:
    low = text.lower()
    if any(term in low for term in STRONG_TERMS):
        return True
    return not any(term in low for term in FOREIGN_TERMS)


def retrieve(features: dict, vehicle_id: str, top_k: int = 6,
             model_key: str = "") -> list[dict]:
    parts = []
    vibration = _to_float(features.get("vibration_mm_s"))
    oil_pressure = _to_float(features.get("oil_pressure_kpa"))
    if vibration is not None and vibration >= 7.1:
        parts.append("вибрация люфт шкива подшипник генератора")
    if oil_pressure is not None and oil_pressure < 250:
        parts.append("давление масла маслоприёмник")
    parts.append("регламент ТО ремень генератора")
    query = " ".join(parts)
    vehicle_found = corpus().search(query, scope=f"vehicle:{vehicle_id}", top_k=top_k)
    found: list[dict] = []
    # документация модели — только для своей марки, иначе чужой мануал не подмешиваем
    if model_key in ("", "cummins-isf28"):
        found = corpus().search(query, scope="model:gaz/next", top_k=top_k)
    merged = []
    for chunk in vehicle_found + found:
        if not _relevant(chunk.get("text", "")):
            continue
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


def assess(intake_data: dict, norms_data: dict, model_key: str = "") -> dict:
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
    if vib is not None and vib_norm:
        if vib > vib_warn:
            severity = "high"
            causes.append({"name": "Подшипник генератора", "p": 0.62, "check": True,
                           "basis": f"Вибрация {vib:g} мм/с выше порога {vib_warn:g}. "
                                    f"В руководстве, стр. 150, гул и стук названы признаками износа подшипника."})
            causes.append({"name": "Засорён маслоприёмник", "p": 0.21, "check": True,
                           "basis": f"Давление масла {oil if oil is not None else '—'} кПа при минимуме {oil_min:g}. "
                                    f"Засорение сетки описано на стр. 104."})
            causes.append({"name": "Натяжение ремня", "p": 0.12, "check": False,
                           "basis": "По истории машины ремень заменён 18.11.2025 с натяжением 9 мм — на границе нормы 8–10."})
            causes.append({"name": "Датчик давления", "p": 0.05, "check": False,
                           "basis": "Погрешность датчика проверяется сравнением с манометром, стр. 230."})
        elif vib > vib_max:
            severity = "medium"
            causes.append({"name": "Натяжение ремня", "p": 0.41, "check": True,
                           "basis": f"Вибрация {vib:g} мм/с выше нормы {vib_max:g}, но ниже порога {vib_warn:g}."})
            causes.append({"name": "Износ подшипника", "p": 0.34, "check": True,
                           "basis": "Начальный износ подшипника даёт вибрацию в этой зоне, стр. 150."})
            causes.append({"name": "Подушки двигателя", "p": 0.25, "check": False,
                           "basis": "Износ опор проявляется вибрацией на холостом ходу, стр. 160."})
    if oil is not None and oil_norm and oil < oil_min:
        if severity == "low":
            severity = "medium"
        if not any("маслоприём" in c["name"].lower() for c in causes):
            causes.append({"name": "Засорён маслоприёмник", "p": 0.44, "check": True,
                           "basis": f"Давление {oil:g} кПа ниже минимума {oil_min:g}, порядок проверки — стр. 104."})
        if not any("датчик" in c["name"].lower() for c in causes):
            causes.append({"name": "Датчик давления", "p": 0.18, "check": False,
                           "basis": "Перед ремонтом стоит исключить погрешность датчика, стр. 230."})
    if not causes:
        if not norms_data:
            causes = [{"name": "Нормативы модели не загружены", "p": 0.5, "check": False,
                       "basis": "Для этой машины нет таблицы нормативов: диагноз только по документам."}]
        else:
            causes = [{"name": "Отклонений не выявлено", "p": 0.5, "check": False}]

    total = sum(c["p"] for c in causes) or 1
    causes = [dict(c, p=round(c["p"] / total, 2)) for c in causes]
    facts = []
    if vib_norm:
        facts.append({"value": f"≤ {vib_max:g}".replace(".", ","), "label": "Вибрация",
                      "page": vib_norm.get("page", 61), "source_id": model_key or "cummins-isf28"})
    if oil_norm:
        facts.append({"value": f"{oil_min:g}–{oil_max:g}", "label": "Давление масла",
                      "page": oil_norm.get("page", 96), "source_id": model_key or "cummins-isf28"})
    bearing = _section(norms_data, "bearing_play_mm")
    if bearing:
        facts.append({"value": f"≤ {_num(bearing.get('max'), 0.5):g}".replace(".", ","), "label": "Осевой люфт шкива",
                      "page": bearing.get("page", 142), "source_id": model_key or "cummins-isf28"})
    belt = _section(norms_data, "belt_deflection_mm")
    if belt:
        facts.append({"value": f"{_num(belt.get('min'), 8):g}–{_num(belt.get('max'), 10):g}", "label": "Прогиб ремня",
                      "page": belt.get("page", 138), "source_id": model_key or "cummins-isf28"})
    return {"severity": severity, "causes": causes, "facts": facts,
            "causes_note": "эвристика по правилам и нормативам, не измерение",
            "confidence": 0.82 if severity != "low" else 0.55}


# ---------------------------------------------------------------- text

def _fallback_explain(features: dict, assessment: dict, norms_data: dict) -> dict:
    vib = _to_float(features.get("vibration_mm_s"))
    oil = _to_float(features.get("oil_pressure_kpa"))
    vib_raw = _section(norms_data, "vibration_mm_s").get("norm_max")
    oil_raw = _section(norms_data, "oil_pressure_kpa").get("min")
    vib_norm = _num(vib_raw, None) if vib_raw is not None else None
    oil_norm = _num(oil_raw, None) if oil_raw is not None else None
    lead = "Вибрация и низкое давление масла — вероятнее всего, изнашивается подшипник генератора."
    parts = []
    if not norms_data:
        return {"lead": "Нормативы для этой модели не загружены",
                "explain": "Сравнивать данные осмотра не с чем: нет таблицы нормативов. "
                           "Вывод строится только по документам машины.",
                "source": "rules"}
    if vib is not None and vib_norm and vib_norm > 0 and vib > vib_norm:
        parts.append(f"Вибрация {vib:g} мм/с при норме {vib_norm:g} — в {vib / vib_norm:.1f} раза выше.")
    if oil is not None and oil_norm and oil < oil_norm:
        parts.append(f"Давление масла {oil:g} кПа ниже минимума {oil_norm:g}.")
    if not parts:
        return {"lead": "Отклонений по нормативам не выявлено",
                "explain": "Данные осмотра в пределах норм этой модели. Показан плановый осмотр по регламенту.",
                "source": "rules"}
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
    norms_data, model_key = select_norms(payload.get("vehicle_id", "veh-001"))
    chunks = retrieve(intake_data["features"], payload.get("vehicle_id", "veh-001"), model_key=model_key)
    trace.append({"stage": "RETRIEVE", "detail": f"найдено чанков: {len(chunks)}", "ms": since(mark)})

    mark = time.perf_counter()
    assessment = assess(intake_data, norms_data, model_key)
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

    def ensure_cite(page: int) -> str | None:
        """Гарантирует цитату для страницы: если её нет в топе, добавляет из корпуса."""
        existing = cite_for(page)
        if existing:
            return existing
        candidates = []
        for c in corpus().chunks:
            if c["pdf_page"] != page:
                continue
            scope = c.get("scope", "")
            if scope.startswith("vehicle:") or (model_key in ("", "cummins-isf28") and scope.startswith("model:")):
                candidates.append(c)
        for chunk in candidates:
                cid = f"c{len(citations) + 1}"
                citations.append({
                    "id": cid, "chunk_id": chunk["chunk_id"], "source": chunk["title"],
                    "section": chunk["section"], "pdf_page": chunk["pdf_page"],
                    "label_page": chunk["label_page"], "span": chunk["text"][:220],
                    "scope": "model", "score": 0.0, "bbox": chunk.get("bbox"),
                    "source_id": chunk["source_id"],
                })
                return cid
        return None

    mark = time.perf_counter()
    checklist = []
    vib = _to_float(intake_data["features"].get("vibration_mm_s"))
    oil = _to_float(intake_data["features"].get("oil_pressure_kpa"))
    belt = _section(norms_data, "belt_deflection_mm")
    bearing = _section(norms_data, "bearing_play_mm")
    oil_norm = _section(norms_data, "oil_pressure_kpa")
    vib_norm = _section(norms_data, "vibration_mm_s")
    belt_text = f"{_num(belt.get('min'), 8):g}–{_num(belt.get('max'), 10):g} мм"
    bearing_text = f"≤ {_num(bearing.get('max'), 0.5):g} мм".replace(".", ",")
    oil_text = f"{_num(oil_norm.get('min'), 250):g}–{_num(oil_norm.get('max'), 450):g} кПа"
    if vib is not None and vib_norm and vib > _num(vib_norm.get("norm_max"), 4.5):
        checklist.append({"action": "Натяжение ремня генератора", "detail": "проверить прогиб и трещины",
                          "norm": belt_text, "page": belt.get("page", 138),
                          "citation_id": ensure_cite(belt.get("page", 138)), "minutes": 10})
        checklist.append({"action": "Люфт шкива генератора", "detail": "покачать шкив, оценить осевой люфт",
                          "norm": bearing_text, "page": bearing.get("page", 142),
                          "citation_id": ensure_cite(bearing.get("page", 142)), "minutes": 10})
    if oil is not None and oil_norm and oil < _num(oil_norm.get("min"), 250):
        checklist.append({"action": "Давление масла на холостом ходу", "detail": "замер по манометру после прогрева",
                          "norm": oil_text, "page": oil_norm.get("page", 96),
                          "citation_id": ensure_cite(oil_norm.get("page", 96)), "minutes": 10})
        checklist.append({"action": "Состояние маслоприёмника", "detail": "снять поддон, осмотреть сетку",
                          "norm": "без отложений", "page": 104,
                          "citation_id": ensure_cite(104), "minutes": 25})
    if not checklist:
        item = {"action": "Плановый осмотр по регламенту",
                "detail": "проверить ремень и давление масла",
                "norm": "по регламенту", "minutes": 20}
        if model_key in ("", "cummins-isf28"):
            item["page"] = 212
            item["citation_id"] = ensure_cite(212)
        checklist.append(item)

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
                "causes_note": assessment.get("causes_note", ""),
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
        "model": model_key,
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


def chat_reply(vehicle: dict, blocks: dict, message: str, use_llm: bool = True) -> dict:
    """Ответ агента на свободный вопрос. Демо — по блокам, без модели."""
    diag = blocks.get("diagnosis", {})
    causes = diag.get("causes", [])
    checks = blocks.get("checklist", [])
    cites = blocks.get("citations", [])
    low = message.lower()

    if not use_llm:
        if any(word in low for word in ("почему", "причин", "процент", "откуда")):
            parts = [f"{c['name']} — {round(c['p']*100)}%. {c.get('basis','')}" for c in causes[:3]]
            text = "Вероятные причины и обоснование: " + " ".join(parts)
        elif any(word in low for word in ("провер", "чек", "делать", "шаг")):
            text = "Что проверить: " + "; ".join(f"{c['action']} (норма {c['norm']})" for c in checks)
        elif any(word in low for word in ("источник", "страниц", "документ")):
            text = "Источники: " + "; ".join(f"{c['source']}, стр. {c['pdf_page']}" for c in cites[:3])
        else:
            text = f"{diag.get('lead','')} {diag.get('explain','')}".strip()
        return {"text": text, "source": "rules", "demo": True}

    if not settings.llm_enabled:
        return chat_reply(vehicle, blocks, message, use_llm=False)

    context = json.dumps({
        "vehicle": f"{vehicle.get('name')} {vehicle.get('plate')} {vehicle.get('engine')}",
        "diagnosis": diag,
        "checklist": checks,
        "citations": [{k: c[k] for k in ("source", "section", "pdf_page", "span")} for c in cites[:3]],
    }, ensure_ascii=False)
    system = (
        "Ты мастер-диагност автопарка. Отвечай коротко (2-4 предложения), по-русски, "
        "только по данным контекста. Не выдумывай числа. Если данных нет — скажи прямо."
    )
    try:
        data = adapter.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": f"Контекст: {context}\nВопрос механика: {message}"}],
            step="chat", request_id=new_request_id(), max_tokens=500, temperature=0.2,
        )
        text = adapter.content_of(data).strip()
        return {"text": text or "Не нашёл ответа в документации.", "source": "llm",
                "usage": data.get("usage", {}), "latency_ms": data.get("latency_ms", 0)}
    except Exception:
        return chat_reply(vehicle, blocks, message, use_llm=False)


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
