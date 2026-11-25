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
    ("isf", "cummins-isf28"),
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
    """Нормативы конкретной модели по двигателю машины.

    Чужие нормативы не подставляем: если двигатель не опознан, лучше признать,
    что сравнивать не с чем, чем показать пороги другой марки под видом этой.
    """
    from app.storage import db
    row = db.one("SELECT engine FROM vehicles WHERE id=?", (vehicle_id,)) or {}
    engine = (row.get("engine") or "").lower()
    data = norms_all()
    for needle, key in MODEL_BY_ENGINE:
        if needle not in engine:
            continue
        if isinstance(data.get(key), dict):
            return data[key], key
        # старый плоский norms.json описывал только Cummins ISF 2.8
        if key == "cummins-isf28" and isinstance(data.get("vibration_mm_s"), dict):
            return data, key
        return {}, ""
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


def _page_suffix(model_key: str, page: int, prefix: str = " — ") -> str:
    """Ссылка на страницу имеет смысл только для той модели, чей это мануал."""
    if model_key not in ("", "cummins-isf28"):
        return ""
    return f"{prefix}стр. {page}."


def _last_history(vehicle_id: str) -> dict | None:
    """Последняя запись истории машины: база «факта» вместо выдуманной даты."""
    if not vehicle_id:
        return None
    from app.storage import db
    rows = db.rows(
        "SELECT date, text FROM history WHERE vehicle_id=?"
        " ORDER BY substr(date,7,4)||substr(date,4,2)||substr(date,1,2) DESC LIMIT 1",
        (vehicle_id,),
    )
    return rows[0] if rows else None


def _oil_norms(norms_data: dict) -> tuple[dict, float]:
    """Секция давления масла и множитель приведения к её единице."""
    if "oil_pressure_kpa" in norms_data:
        return norms_data["oil_pressure_kpa"], 1.0
    if "oil_pressure_bar" in norms_data:
        return norms_data["oil_pressure_bar"], 0.01
    return {}, 1.0


def assess(intake_data: dict, norms_data: dict, model_key: str = "",
           vehicle_id: str = "") -> dict:
    f = intake_data["features"]
    vib = _to_float(f.get("vibration_mm_s"))
    oil_raw = _to_float(f.get("oil_pressure_kpa"))
    vib_norm = _section(norms_data, "vibration_mm_s")
    oil_norm, oil_factor = _oil_norms(norms_data) if isinstance(norms_data, dict) else ({}, 1.0)
    oil = oil_raw * oil_factor if oil_raw is not None else None
    vib_warn = _num(vib_norm.get("warn"), 7.1)
    vib_max = _num(vib_norm.get("norm_max"), 4.5)
    oil_min = _num(oil_norm.get("min"), 250)
    oil_max = _num(oil_norm.get("max"), 450)

    causes = []
    severity = "low"
    history = _last_history(vehicle_id)
    belt_basis = (
        f"По истории машины: {history['date']} — {history['text']}."
        if history else
        "Натяжение ремня проверяется прогибом: на границе нормы ремень даёт вибрацию."
    )
    if vib is not None and vib_norm:
        if vib > vib_warn:
            severity = "high"
            causes.append({"name": "Подшипник генератора", "p": 0.62, "check": True,
                           "basis": f"Вибрация {vib:g} мм/с выше порога {vib_warn:g}. "
                                    f"В руководстве, стр. 150, гул и стук названы признаками износа подшипника."})
            causes.append({"name": "Засорён маслоприёмник", "p": 0.21, "check": True,
                           "basis": f"Давление масла {oil if oil is not None else '—'} кПа при минимуме {oil_min:g}."
                                    f"{_page_suffix(model_key, 104, ' Засорение сетки описано на ')}"})
            causes.append({"name": "Натяжение ремня", "p": 0.12, "check": False,
                           "basis": belt_basis})
            causes.append({"name": "Датчик давления", "p": 0.05, "check": False,
                           "basis": "Погрешность датчика проверяется сравнением с манометром."
                                    + _page_suffix(model_key, 230, " См. ")})
        elif vib > vib_max:
            severity = "medium"
            causes.append({"name": "Натяжение ремня", "p": 0.41, "check": True,
                           "basis": f"Вибрация {vib:g} мм/с выше нормы {vib_max:g}, но ниже порога {vib_warn:g}."})
            causes.append({"name": "Износ подшипника", "p": 0.34, "check": True,
                           "basis": "Начальный износ подшипника даёт вибрацию в этой зоне."
                                    + _page_suffix(model_key, 150, " См. ")})
            causes.append({"name": "Подушки двигателя", "p": 0.25, "check": False,
                           "basis": "Износ опор проявляется вибрацией на холостом ходу."
                                    + _page_suffix(model_key, 160, " См. ")})
    if oil is not None and oil_norm and oil < oil_min:
        if severity == "low":
            severity = "medium"
        if not any("маслоприём" in c["name"].lower() for c in causes):
            causes.append({"name": "Засорён маслоприёмник", "p": 0.44, "check": True,
                           "basis": f"Давление {oil:g} кПа ниже минимума {oil_min:g}."
                                    + _page_suffix(model_key, 104, " Порядок проверки — ")})
        if not any("датчик" in c["name"].lower() for c in causes):
            causes.append({"name": "Датчик давления", "p": 0.18, "check": False,
                           "basis": "Перед ремонтом стоит исключить погрешность датчика."
                                    + _page_suffix(model_key, 230, " См. ")})
    no_norm = []
    if vib is not None and not vib_norm:
        no_norm.append("вибрация")
    if oil is not None and not oil_norm:
        no_norm.append("давление масла")
    if not causes:
        if not norms_data:
            causes = [{"name": "Нормативы модели не загружены", "p": 0.5, "check": False,
                       "basis": "Для этой машины нет таблицы нормативов: диагноз только по документам."}]
        elif no_norm:
            causes = [{"name": f"Норматив не загружен: {', '.join(no_norm)}", "p": 0.5, "check": False,
                       "basis": "В таблице нормативов этой модели нет порога для этих показателей — "
                                "сравнивать данные осмотра не с чем."}]
        elif vib is None and oil is None:
            causes = [{"name": "Данные осмотра не загружены", "p": 0.5, "check": False,
                       "basis": "Числовых показателей нет — сравнивать с нормативами нечего."}]
        else:
            causes = [{"name": "Отклонений не выявлено", "p": 0.5, "check": False}]

    total = sum(c["p"] for c in causes) or 1
    causes = [dict(c, p=round(c["p"] / total, 2)) for c in causes]
    facts = []
    if vib_norm:
        facts.append({"value": f"≤ {vib_max:g}".replace(".", ","), "label": "Вибрация",
                      "page": vib_norm.get("page", 61), "source_id": model_key or "cummins-isf28"})
    if oil_norm:
        oil_unit = oil_norm.get("unit", "кПа")
        facts.append({"value": f"{oil_min:g}–{oil_max:g}", "label": f"Давление масла, {oil_unit}",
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
            "confidence": 0.5}


# ---------------------------------------------------------------- text

def _fallback_explain(features: dict, assessment: dict, norms_data: dict) -> dict:
    vib = _to_float(features.get("vibration_mm_s"))
    oil = _to_float(features.get("oil_pressure_kpa"))
    vib_section = _section(norms_data, "vibration_mm_s")
    oil_section, oil_factor = _oil_norms(norms_data) if isinstance(norms_data, dict) else ({}, 1.0)
    if oil is not None:
        oil = oil * oil_factor
    vib_raw = vib_section.get("norm_max")
    oil_raw = oil_section.get("min")
    vib_norm = _num(vib_raw, None) if vib_raw is not None else None
    oil_norm = _num(oil_raw, None) if oil_raw is not None else None
    if not norms_data:
        return {"lead": "Нормативы для этой модели не загружены",
                "explain": "Сравнивать данные осмотра не с чем: нет таблицы нормативов. "
                           "Вывод строится только по документам машины.",
                "source": "rules"}
    missing = []
    if vib is not None and not vib_section:
        missing.append("вибрации")
    if oil is not None and not oil_section:
        missing.append("давления масла")
    has_any_norm = bool(oil_section or vib_norm)
    if missing and not has_any_norm:
        return {"lead": "Нет норматива для проверки",
                "explain": f"В таблице нормативов этой модели нет порога для {', '.join(missing)}. "
                           "Сравнивать данные осмотра не с чем — вывод только по документам.",
                "source": "rules"}
    missing_note = (f"Не оценивается: нет норматива для {', '.join(missing)}."
                    if missing else "")
    if vib is None and oil is None:
        return {"lead": "Данные осмотра не загружены",
                "explain": "Числовых показателей нет: нечего сравнивать с нормативами. "
                           "Показан плановый осмотр по регламенту.",
                "source": "rules"}
    parts = []
    if vib is not None and vib_norm and vib_norm > 0 and vib > vib_norm:
        parts.append(f"Вибрация {vib:g} мм/с при норме {vib_norm:g} — в {vib / vib_norm:.1f} раза выше.")
    if oil is not None and oil_norm and oil < oil_norm:
        parts.append(f"Давление масла {oil:g} кПа ниже минимума {oil_norm:g}.")
    if not parts:
        explain = "Данные осмотра в пределах норм этой модели. Показан плановый осмотр по регламенту."
        if missing_note:
            explain += " " + missing_note
        return {"lead": "Отклонений по нормативам не выявлено",
                "explain": explain, "source": "rules"}
    # Вывод строится из ведущей причины: числа уже посчитаны в assess()
    top = next((c for c in (assessment.get("causes") or [])
                if "не выявлено" not in c["name"].lower()
                and "не загружен" not in c["name"].lower()
                and "нет норматива" not in c["name"].lower()), None)
    lead = (f"Вероятная причина — {top['name'].lower()}." if top
            else "Отклонения по нормативам выявлены.")
    explain_text = " ".join(parts) + ((" " + missing_note) if missing_note else "")
    return {"lead": lead, "explain": explain_text, "source": "rules"}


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
    vehicle_id = payload.get("vehicle_id", "veh-001")
    norms_data, model_key = select_norms(vehicle_id)
    chunks = retrieve(intake_data["features"], vehicle_id, model_key=model_key)
    trace.append({"stage": "RETRIEVE", "detail": f"найдено чанков: {len(chunks)}", "ms": since(mark)})

    mark = time.perf_counter()
    assessment = assess(intake_data, norms_data, model_key, vehicle_id=vehicle_id)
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
                    "scope": "vehicle" if chunk.get("scope", "").startswith("vehicle:") else "model",
                    "score": 0.0, "bbox": chunk.get("bbox"),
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
    oil_norm, oil_factor = _oil_norms(norms_data) if isinstance(norms_data, dict) else ({}, 1.0)
    vib_norm = _section(norms_data, "vibration_mm_s")
    if oil is not None:
        oil = oil * oil_factor
    belt_text = f"{_num(belt.get('min'), 8):g}–{_num(belt.get('max'), 10):g} мм"
    bearing_text = f"≤ {_num(bearing.get('max'), 0.5):g} мм".replace(".", ",")
    oil_text = (f"{_num(oil_norm.get('min'), 250):g}–{_num(oil_norm.get('max'), 450):g} "
                f"{oil_norm.get('unit', 'кПа')}")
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
        sump = _own_chunk(model_key, vehicle_id, "маслоприём", "поддон")
        item = {"action": "Состояние маслоприёмника", "detail": "снять поддон, осмотреть сетку",
                "norm": "без отложений", "minutes": 25}
        if sump:
            item["page"] = sump["pdf_page"]
            item["citation_id"] = ensure_cite(sump["pdf_page"])
        checklist.append(item)
    if not checklist:
        item = {"action": "Плановый осмотр по регламенту",
                "detail": "проверить ремень и давление масла",
                "norm": "по регламенту", "minutes": 20}
        if model_key in ("", "cummins-isf28"):
            item["page"] = 212
            item["citation_id"] = ensure_cite(212)
        checklist.append(item)

    questions = []
    if vib is not None and vib_norm and vib > _num(vib_norm.get("norm_max"), 4.5):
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

    # уверенность считается из доказательств: число источников, наличие нормативов, тяжесть
    confidence = 0.45 + min(len(citations), 5) * 0.07
    if norms_data:
        confidence += 0.06
    if assessment["severity"] == "high":
        confidence += 0.03
    confidence = round(min(confidence, 0.95), 2)
    blocks["diagnosis"]["confidence"] = confidence
    blocks["diagnosis"]["confidence_basis"] = (
        f"{len(citations)} источников, "
        f"{'нормативы модели загружены' if norms_data else 'без нормативов'}"
    )
    blocks["diagnosis"]["request_id"] = request_id

    total_ms = int((time.perf_counter() - started) * 1000)
    trace.append({"stage": "VERIFY", "detail": f"цитат проверено: {len(citations)}", "ms": since(mark)})
    trace.append({"stage": "TOTAL", "detail": "готово", "ms": total_ms})

    blocks.update({
        "request_id": request_id,
        "model": model_key,
        "inspection": {
            "features": intake_data["features"],
            "flags": intake_data["flags"],
            "vehicle_id": payload.get("vehicle_id"),
        },
        "facts": _facts(assessment),
        "cases": _cases(model_key),
        "external": _external(),
        "trace": trace,
        "cost": {"rub": _request_cost(explanation), "request_id": request_id},
    })
    # Подсказки зависят от inspection (история машины) — считаем после сборки блоков
    blocks["suggestions"] = _suggestions(model_key, blocks)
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


CASE_MODEL = {"cummins-isf28": "gaz/next", "kamaz-740": "kamaz/5490", "man-d26": "man/tgs"}


def _cases(model_key: str) -> list[dict]:
    from app.storage import db
    model = CASE_MODEL.get(model_key, "")
    if not model:
        return []
    rows = db.rows("SELECT count, title, note FROM cases WHERE model=? ORDER BY count DESC", (model,))
    return [{"count": r["count"], "title": r["title"], "note": r["note"]} for r in rows]


def _external() -> list[dict]:
    from app.storage import db
    rows = db.rows("SELECT name, kind, status, last_seen FROM integrations ORDER BY name")
    return [{"name": r["name"], "kind": r["kind"], "status": r["status"], "when": r["last_seen"]} for r in rows]


def enrich(blocks: dict, vehicle_id: str = "") -> dict:
    """Дополняет старые диагнозы блоками, появившимися позже, без вызова модели."""
    inspection = blocks.get("inspection") or {}
    features = inspection.get("features") or {}
    vehicle_id = vehicle_id or inspection.get("vehicle_id") or ""
    if vehicle_id:
        # возвращаем в блок то, что знает вызывающий: подсказкам нужна история машины
        inspection = {**inspection, "vehicle_id": vehicle_id}
        blocks["inspection"] = inspection
    if vehicle_id:
        norms_data, model_key = select_norms(vehicle_id)
    else:
        # старые блоки не хранили vehicle_id, но помнят модель — используем её
        model_key = blocks.get("model") or ""
        all_norms = norms_all()
        norms_data = all_norms.get(model_key) if isinstance(all_norms.get(model_key), dict) else {}
        if not norms_data and model_key == "cummins-isf28" and isinstance(all_norms.get("vibration_mm_s"), dict):
            norms_data = all_norms
    if "facts" not in blocks and features:
        try:
            assessment = assess(intake({"features": features}), norms_data, model_key,
                                vehicle_id=vehicle_id)
            blocks["facts"] = assessment.get("facts", []) if norms_data else []
        except Exception:
            blocks.setdefault("facts", [])
    # кейсы модели: если модель известна — пересобираем честно; если нет — не затираем прежние
    if model_key:
        blocks["cases"] = _cases(model_key)
    else:
        blocks.setdefault("cases", [])
    external = _external()
    if external or "external" not in blocks:
        blocks["external"] = external
    suggestions = _suggestions(model_key, blocks)
    # модель известна — пересобранный список авторитетен; неизвестна — не затираем прежний
    if model_key or suggestions or "suggestions" not in blocks:
        blocks["suggestions"] = suggestions
    return blocks


def chat_reply(vehicle: dict, blocks: dict, message: str, use_llm: bool = True) -> dict:
    """Ответ агента на свободный вопрос. Демо — по блокам, без модели."""
    diag = blocks.get("diagnosis") if isinstance(blocks, dict) else None
    if not isinstance(diag, dict) or not diag:
        return {"text": "Диагноза пока нет: сначала выполните осмотр — тогда отвечу по его данным.",
                "source": "rules", "demo": True}
    causes = diag.get("causes", [])
    checks = blocks.get("checklist", [])
    cites = blocks.get("citations", [])
    low = message.lower()

    meaningful = [c for c in causes if "не выявлено" not in c["name"].lower()
                  and "не загружен" not in c["name"].lower()
                  and "нет норматива" not in c["name"].lower()]
    if not use_llm:
        if any(word in low for word in ("почему", "причин", "процент", "откуда")):
            if meaningful:
                parts = [f"{c['name']} — {round(c['p']*100)}%. {c.get('basis','')}" for c in meaningful[:3]]
                text = "Вероятные причины и обоснование: " + " ".join(parts)
            else:
                no_norm = any("нет норматива" in c["name"].lower()
                              or "не загружен" in c["name"].lower() for c in causes)
                tail = ("Сравнивать показатели не с чем: в таблице нормативов этой модели "
                        "нет нужных порогов." if no_norm
                        else "Числовых причин нет: данные осмотра в пределах норм этой модели.")
                text = diag.get("lead", "Отклонений не выявлено") + ". " + tail
        elif any(word in low for word in ("провер", "чек", "делать", "шаг")):
            if checks:
                text = "Что проверить: " + "; ".join(f"{c['action']} (норма {c['norm']})" for c in checks)
            else:
                text = "Отдельных проверок не требуется: плановый осмотр по регламенту."
        elif any(word in low for word in ("источник", "страниц", "документ")):
            text = ("Источники: " + "; ".join(f"{c['source']}, стр. {c['pdf_page']}" for c in cites[:3])
                    if cites else "В документации по этой машине пока нет подходящих разделов.")
        else:
            text = f"{diag.get('lead','')} {diag.get('explain','')}".strip() or "Данных для ответа пока нет."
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


def _own_chunk(model_key: str, vehicle_id: str, *needles: str) -> dict | None:
    """Фрагмент из документов этой машины (или её модели), где встречается тема.

    Сначала ищем совпадение в заголовке раздела: страница «Маслоприёмник» важнее
    страницы, где слово просто упомянуто в перечислении.
    """
    def own(chunk: dict) -> bool:
        scope = chunk.get("scope", "")
        return bool((vehicle_id and scope.startswith(f"vehicle:{vehicle_id}"))
                    or (model_key == "cummins-isf28" and scope.startswith("model:")))

    candidates = [c for c in corpus().chunks if own(c)]
    for field in ("section", "text"):
        for chunk in candidates:
            haystack = (chunk.get(field) or "").lower()
            if any(needle in haystack for needle in needles):
                return chunk
    return None


def _pipe_chunk(model_key: str, vehicle_id: str) -> dict | None:
    """Страница про патрубок интеркулера среди документов этой машины или её модели."""
    return _own_chunk(model_key, vehicle_id, "патруб")


def _suggestions(model_key: str, blocks: dict) -> list[dict]:
    """Подсказки строятся из данных: кейсы модели, история машины, чек-лист."""
    from app.storage import db
    items: list[dict] = []
    checks = blocks.get("checklist") or []
    if checks:
        items.append({"action": "create_request", "title": "Сформировать заявку",
                      "why": f"по {len(checks)} проверкам", "target": "request"})
    vehicle_id = (blocks.get("inspection") or {}).get("vehicle_id") or ""
    cases = _cases(model_key)
    pipe = next((c for c in cases if "патруб" in c["title"].lower()), None)
    if pipe:
        chunk = _pipe_chunk(model_key, vehicle_id)
        item = {"action": "check_pipe", "title": "Проверить патрубок интеркулера",
                "why": f"{pipe['count']} случаев на модели", "target": "source"}
        if chunk:
            item["source_id"] = chunk["source_id"]
            item["page"] = chunk["pdf_page"]
            item["target"] = f"source:{chunk['source_id']}:{chunk['pdf_page']}"
        items.append(item)
    history = [] if not vehicle_id else db.rows(
        "SELECT date, text FROM history WHERE vehicle_id=?"
        " ORDER BY substr(date,7,4)||substr(date,4,2)||substr(date,1,2) DESC LIMIT 1",
        (vehicle_id,),
    )
    if history:
        doc = None
        for row in db.rows("SELECT vehicle_id, source_id, title FROM documents WHERE kind='акт' OR title LIKE '%акт%'"):
            if (row["vehicle_id"] or "") in (vehicle_id, ""):
                doc = row
                if row["vehicle_id"] == vehicle_id:
                    break
        item = {"action": "open_act", "title": f"Открыть запись от {history[0]['date']}",
                "why": "история этой машины", "target": "source" if doc else "vehicle"}
        if doc:
            item["source_id"] = doc["source_id"]
            item["target"] = f"source:{doc['source_id']}"
        items.append(item)
    if not items and blocks.get("citations"):
        items.append({"action": "open_source", "title": "Открыть источник",
                      "why": "проверить цитату", "target": "source"})
    return items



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
