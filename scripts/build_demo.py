"""Собирает статическую «Песочницу» рядом с проектом.

Запуск:
    ./.venv/bin/python -m scripts.build_demo
    ./.venv/bin/python -m scripts.build_demo --out "/path/to/demo-stand"

Песочница не содержит Python, LLM, БД и настоящих руководств. Только статические
файлы, вымышленные данные и перехват /api/* в браузере.
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
import shutil
from datetime import datetime, timedelta, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT.parent / "demo-stand"
ASSETS = ROOT / "scripts" / "demo_assets"

ENGINES = [
    {"id": "demo2-re", "engine": "DEMO-2.0", "title": "DEMO-2.0. Демонстрационное руководство",
     "designation": "DEMO-2.0 РЭ", "pages": 12},
    {"id": "demo4-re", "engine": "DEMO-4.0", "title": "DEMO-4.0. Демонстрационное руководство",
     "designation": "DEMO-4.0 РЭ", "pages": 10},
    {"id": "demo6-re", "engine": "DEMO-6.0", "title": "DEMO-6.0. Демонстрационное руководство",
     "designation": "DEMO-6.0 РЭ", "pages": 8},
]
SECTIONS = [
    "Общие сведения", "Технические данные", "Регламент обслуживания",
    "Проверка масла", "Клапанный механизм", "Система охлаждения",
    "Топливная система", "Электрика", "Диагностика", "Приложения",
    "Схемы", "Контрольные точки",
]
SCENARIOS = {
    "F01": {
        "title": "Клапанный механизм", "risk": "high", "score": 0.93,
        "desc": "Демо-стук в верхней части двигателя.",
        "cause": "Демо-причина: клапанный механизм",
        "checks": [
            ("Проверить зазор клапанов", "Проверить щупом на холодном двигателе", 5, "0,20…0,30 мм"),
            ("Проверить гидротолкатели", "Проверить усилие и отсутствие стука", 5, ""),
            ("Проверить натяжение ремня", "Осмотреть ремень и натяжитель", 4, ""),
        ],
    },
    "F03": {
        "title": "Система смазки", "risk": "high", "score": 0.88,
        "desc": "Демо-снижение давления масла.",
        "cause": "Демо-причина: система смазки",
        "checks": [
            ("Проверить уровень масла", "Проверить на ровной площадке", 4, "4,5…5,5 л"),
            ("Проверить давление масла", "Замерить на прогретом двигателе", 4, "2,0…4,0 бар"),
            ("Проверить датчик давления", "Сверить показания с манометром", 9, ""),
        ],
    },
    "F07": {
        "title": "Топливная аппаратура", "risk": "medium", "score": 0.76,
        "desc": "Демо-неравномерная подача топлива.",
        "cause": "Демо-причина: топливная аппаратура",
        "checks": [
            ("Проверить топливный фильтр", "Осмотреть и заменить при загрязнении", 7, ""),
            ("Проверить форсунки", "Проверить распыл и обратный слив", 7, ""),
            ("Проверить давление топлива", "Замерить на рампе", 9, "3,0…4,5 бар"),
        ],
    },
    "F09": {
        "title": "Система охлаждения", "risk": "medium", "score": 0.71,
        "desc": "Демо-перегрев на нагрузке.",
        "cause": "Демо-причина: система охлаждения",
        "checks": [
            ("Проверить уровень антифриза", "Проверить на холодном двигателе", 6, ""),
            ("Проверить термостат", "Проверить открытие", 6, ""),
            ("Проверить вентилятор", "Проверить включение", 8, ""),
        ],
    },
    "F11": {
        "title": "Рециркуляция отработавших газов", "risk": "high", "score": 0.92,
        "desc": "Демо-изменение тона впуска.",
        "cause": "Демо-причина: клапан EGR",
        "checks": [
            ("Проверить клапан EGR", "Осмотреть и проверить ход", 7, ""),
            ("Проверить трубки EGR", "Проверить герметичность", 7, ""),
            ("Проверить датчик", "Сверить показания", 9, ""),
        ],
    },
}


def page_text(engine: dict, page: int) -> tuple[str, str]:
    section = SECTIONS[(page - 1) % len(SECTIONS)]
    text = (
        f"{section}. Демонстрационная страница {page} руководства {engine['designation']}. "
        f"Проверить узел DEMO-{page:02d}, затяжку крепежа и отсутствие люфта. "
        f"Контрольный параметр: {page + 1},{page % 9} ед. ДЕМО. "
        "Все данные вымышлены и служат только для показа интерфейса."
    )
    return section, text


def make_sources() -> tuple[dict, list]:
    sources, manuals = {}, []
    for engine in ENGINES:
        pages = []
        for page in range(1, engine["pages"] + 1):
            section, text = page_text(engine, page)
            pages.append({"page": page, "section": section, "text": text})
        sources[engine["id"]] = {
            "source_id": engine["id"], "title": engine["title"],
            "designation": engine["designation"], "page_count": engine["pages"],
            "pages": pages,
        }
        manuals.append({"id": engine["id"], "title": engine["title"], "engine": engine["engine"],
                        "designation": engine["designation"], "pages": engine["pages"]})
    # Демо-акт конкретной машины
    sources["demo-act-1"] = {
        "source_id": "demo-act-1", "title": "Акт ТО · DEMO-001",
        "designation": "DEMO-ACT-1", "page_count": 2,
        "pages": [
            {"page": 1, "section": "Акт ТО", "text": "Демо-акт технического обслуживания DEMO-001. Вымышленные данные."},
            {"page": 2, "section": "Работы", "text": "Демо-работы: замена масла, проверка ремня. Вымышленные данные."},
        ],
    }
    return sources, manuals


def make_vehicle(spec: tuple, index: int, sources: dict) -> tuple[dict, dict | None]:
    vid, name, plate, engine_name, status, fault = spec
    engine = next(e for e in ENGINES if e["engine"] == engine_name)
    checked = (datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc) + timedelta(days=index)).isoformat()
    session = {
        "session_id": f"S-DEMO-{index + 1:03d}", "vehicle_id": vid, "checked_at": checked,
        "status": status, "anomaly_type": fault, "anomaly_title": SCENARIOS.get(fault, {}).get("title"),
        "anomaly_score": SCENARIOS.get(fault, {}).get("score"),
        "confidence": 0.9 if fault else 0.0, "signal_quality": "good" if status != "check_failed" else "bad",
        "description": SCENARIOS.get(fault, {}).get("desc", "Демонстрационная проверка."),
        "model_version": "sandbox-1",
    }
    docs = [{
        "id": engine["id"], "source_id": engine["id"], "title": engine["title"],
        "kind": "руководство", "pages": engine["pages"], "scope": f"model:{engine_name}",
        "lang": "RU", "status": "в индексе", "translated": 0, "vehicle_id": "",
    }]
    if vid in ("DEMO-001", "DEMO-002", "DEMO-007"):
        docs.append({
            "id": "demo-act-1", "source_id": "demo-act-1", "title": "Акт ТО · DEMO-001",
            "kind": "акт", "pages": 2, "scope": f"vehicle:{vid}", "lang": "RU",
            "status": "в индексе", "translated": 0, "vehicle_id": vid,
        })
    vehicle = {
        "id": vid, "name": name, "plate": plate, "year": 2024, "engine": engine_name,
        "mileage": 42000 + index * 3500, "make": "Демо-Тех", "model": name,
        "fuel": "дизель", "garage_no": f"П-{index + 1:02d}", "vin": f"DEMOX000000000{index + 1:03d}",
        "is_demo": 1, "sessions": [] if status == "none" else [session],
        "documents": docs, "inspection_request": None,
    }
    if vid == "DEMO-011":
        vehicle["inspection_request"] = {"id": "irq-demo-1", "status": "pending",
                                          "created_at": "2026-11-26T10:00:00+00:00"}
    if status == "none":
        return vehicle, None
    diagnosis_id = f"diag-demo-{index + 1:03d}"
    vehicle["diagnosis_id"] = diagnosis_id
    blocks = make_blocks(vehicle, session, fault, sources)
    diagnosis = {"id": diagnosis_id, "vehicle_id": vid, "session_id": session["session_id"],
                 "status": status, "blocks": blocks}
    return vehicle, diagnosis


def make_blocks(vehicle: dict, session: dict, fault: str | None, sources: dict) -> dict:
    engine = next(e for e in ENGINES if e["engine"] == vehicle["engine"])
    base = {
        "request_id": f"demo-{vehicle['id']}-{session['session_id']}",
        "model": vehicle["engine"], "session_id": session["session_id"], "demo": True,
        "inspection": {"vehicle_id": vehicle["id"], "features": {}, "flags": []},
        "cost": {"rub": 0.0},
    }
    if session["status"] == "normal":
        base.update({
            "abstain": False,
            "diagnosis": {"lead": "Значимых отклонений не обнаружено.",
                          "explain": "Демонстрационная норма: акустическая картина в пределах демо-порогов.",
                          "risk": "low", "confidence": 0.86,
                          "causes": [{"name": "Отклонений не выявлено", "p": 1.0, "check": False,
                                      "basis": "Демонстрационные данные."}],
                          "consequence": "Можно продолжать эксплуатацию.", "source": "ml",
                          "causes_note": "демо-вердикт", "confidence_basis": "демо-данные",
                          "untrusted_note": ""},
            "citations": [], "checklist": [], "questions": [], "facts": [],
            "cases": [{"count": 3, "title": "Плановое ТО", "note": "демо"}],
            "suggestions": [], "trace": trace(vehicle, session, None, [], [], "normal"),
        })
        return base
    if session["status"] == "check_failed":
        base.update({
            "abstain": True,
            "diagnosis": {"lead": "Сбой проверки: запись непригодна.",
                          "explain": "Демо-запись не позволяет сделать вывод.",
                          "risk": "low", "confidence": 0.0,
                          "causes": [{"name": "Запись непригодна", "p": 0.0, "check": False,
                                      "basis": "Демо-качество сигнала."}],
                          "consequence": "Нужна повторная запись.", "source": "ml",
                          "causes_note": "демо-вердикт", "confidence_basis": "нет сигнала",
                          "untrusted_note": ""},
            "citations": [], "checklist": [], "questions": [], "facts": [], "cases": [],
            "suggestions": [], "trace": trace(vehicle, session, None, [], [], "check_failed"),
        })
        return base
    scenario = SCENARIOS[fault]
    citations, checklist = [], []
    for number, (action, detail, page, norm) in enumerate(scenario["checks"], start=1):
        citation_id = f"c{number}"
        citations.append({
            "id": citation_id, "source_id": engine["id"], "source": engine["designation"],
            "section": SECTIONS[(page - 1) % len(SECTIONS)], "pdf_page": page,
            "label_page": page, "span": f"Демо-фрагмент страницы {page}: {detail}.",
            "scope": "model", "score": 12.0 - number, "bbox": None,
        })
        checklist.append({
            "action": action, "full": action, "detail": detail, "norm": norm,
            "numbers": [norm] if norm else [], "source": engine["designation"], "scope": "model",
            "source_id": engine["id"], "page": page, "citation_id": citation_id,
            "minutes": 8, "verified": True if norm else None, "ocr": False,
        })
    base.update({
        "abstain": False,
        "diagnosis": {
            "lead": scenario["title"],
            "explain": scenario["desc"],
            "risk": scenario["risk"], "confidence": 0.9,
            "causes": [{"name": scenario["cause"], "p": scenario["score"], "check": True,
                        "kind": "ml", "type": fault, "basis": scenario["desc"]}],
            "causes_kind": "ml", "ml_score": scenario["score"], "ml_confidence": 0.9,
            "risk_rule": "Демо-правило: высокий риск при оценке ≥ 0,70.",
            "consequence": f"Риск {scenario['risk']}. Начните с проверок в блоке «Что проверить».",
            "source": "ml", "causes_note": "демо-вердикт и руководство",
            "confidence_basis": "демо-уверенность", "untrusted_note": "",
        },
        "citations": citations, "checklist": checklist, "questions": [],
        "facts": [{"value": norm, "label": action, "page": page, "source_id": engine["id"]}
                  for action, _, page, norm in scenario["checks"] if norm],
        "cases": [{"count": 4, "title": "Похожий демо-случай", "note": "вымышленные данные"}],
        "suggestions": [{"action": "create_request", "title": "Сформировать заявку",
                         "why": "по проверкам", "target": "request"}],
        "trace": trace(vehicle, session, fault, citations, checklist, session["status"]),
        "external": [{"name": "1С:ТОиР", "kind": "демо"},
                     {"name": "Файловое хранилище", "kind": "демо"}] if vehicle["id"] == "DEMO-002" else [],
    })
    return base


def trace(vehicle: dict, session: dict, fault: str | None, citations: list,
          checklist: list, status: str) -> list:
    steps = [{"stage": "ML", "title": "Акустическая диагностика",
              "detail": f"Демо-вердикт: {status}, {fault or 'без отклонения'}.",
              "meaning": "Демонстрационный результат ML.", "source": "песочница"}]
    if status == "anomaly":
        steps += [
            {"stage": "RAG", "title": "Поиск в руководстве",
             "detail": f"Демо-страниц: {len(citations)}.", "meaning": "Источники только этого двигателя.",
             "source": "демо-руководство"},
            {"stage": "VERIFY", "title": "Сверка чисел",
             "detail": f"Проверок: {len(checklist)}.", "meaning": "Числа сверяются с демо-страницей.",
             "source": "демо-текст"},
            {"stage": "VERDICT", "title": "Вердикт и заявка",
             "detail": "Демо-риск и проверки.", "meaning": "Заявка доступна после проверок.",
             "source": "правила песочницы"},
        ]
    else:
        steps.append({"stage": "VERDICT", "title": "Вердикт",
                      "detail": f"Демо-статус: {status}.", "meaning": "Демо-сценарий.",
                      "source": "правила песочницы"})
    return steps


def make_calls(vehicles: list) -> list:
    rows = []
    for index in range(20):
        vid = vehicles[index % len(vehicles)]["id"]
        cached = index % 3 == 0
        tin = 1200 + index * 37
        tout = 160 + index * 9
        rows.append({
            "ts": (datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc) + timedelta(minutes=index * 7)).isoformat(),
            "request_id": f"demo-{index:03d}", "scenario": "sandbox", "vehicle_id": vid,
            "step": ["diagnose", "checks", "agent", "chat"][index % 4],
            "retry_index": 0, "provider": "sandbox", "model": "demo-model",
            "input_tokens": tin, "cached_tokens": tin if cached else 0,
            "output_tokens": tout, "reasoning_tokens": 0, "latency_ms": 300 + index * 20,
            "cost_rub": 0.0 if cached else round((tin / 1000) * 0.3 + (tout / 1000) * 0.5, 4),
            "saved_rub": round((tin / 1000) * 0.3, 4) if cached else 0.0,
            "tariff_version": "sandbox", "cached_response": cached,
        })
    return rows


def make_fault_codes(sources: dict) -> list:
    return [
        {"id": "fc-1", "spn": 100, "fmi": 1, "code": "DEMO-100-1", "title": "Низкое давление масла",
         "description": "Демо-код: проверить датчик и насос.", "severity": "high",
         "actions": "Проверить датчик;Проверить насос", "source_id": "demo2-re", "page": 4,
         "engines": "DEMO-2.0", "vin_prefixes": "DEMOX", "status": "active", "version": "sandbox"},
        {"id": "fc-2", "spn": 100, "fmi": 2, "code": "DEMO-100-2", "title": "Высокое давление масла",
         "description": "Демо-код: проверить редукционный клапан.", "severity": "medium",
         "actions": "Проверить клапан", "source_id": "demo2-re", "page": 4,
         "engines": "DEMO-2.0", "vin_prefixes": "DEMOX", "status": "active", "version": "sandbox"},
        {"id": "fc-3", "spn": 190, "fmi": 0, "code": "DEMO-190-0", "title": "Перегрев двигателя",
         "description": "Демо-код: проверить охлаждение.", "severity": "high",
         "actions": "Проверить антифриз;Проверить термостат", "source_id": "demo4-re", "page": 6,
         "engines": "DEMO-4.0", "vin_prefixes": "DEMOX", "status": "active", "version": "sandbox"},
        {"id": "fc-4", "spn": 190, "fmi": 2, "code": "DEMO-190-2", "title": "Низкий уровень охлаждающей жидкости",
         "description": "Демо-код: проверить уровень и утечки.", "severity": "medium",
         "actions": "Проверить уровень", "source_id": "demo4-re", "page": 6,
         "engines": "DEMO-4.0", "vin_prefixes": "DEMOX", "status": "active", "version": "sandbox"},
        {"id": "fc-5", "spn": 641, "fmi": 5, "code": "DEMO-641-5", "title": "Клапан EGR",
         "description": "Демо-код: проверить ход клапана.", "severity": "medium",
         "actions": "Проверить клапан EGR", "source_id": "demo6-re", "page": 7,
         "engines": "DEMO-6.0", "vin_prefixes": "DEMOX", "status": "active", "version": "sandbox"},
    ]


def make_station() -> dict:
    return {
        "skill": {"name": "Цифровой механик", "status": "active", "version": "sandbox-1",
                  "protocol": "station-skill/1"},
        "device": {"model": "Яндекс Станция", "name": "Песочница", "id": "SB-01",
                   "online": True, "signal": "отличный", "last_ping": "2026-11-27T10:00:00+00:00"},
        "account": {"name": "Сервисный аккаунт", "home": "Песочница"},
        "sync": {"last_sync": "", "count": 0},
        "metrics": {"commands_total": 0, "checks": 0, "last_command": ""},
        "commands": [
            {"id": "start", "phrase": "Алиса, запусти Цифровой механик", "description": "Активировать навык"},
            {"id": "check_vehicle", "phrase": "Алиса, проверь машину {plate}", "description": "Найти машину и запустить проверку"},
            {"id": "what_to_check", "phrase": "Алиса, что проверить?", "description": "Прочитать первый пункт"},
            {"id": "record_result", "phrase": "Алиса, запиши результат проверки", "description": "Сохранить результат"},
            {"id": "create_request", "phrase": "Алиса, создай заявку", "description": "Сформировать заявку"},
        ],
    }


def demo_data() -> dict:
    sources, manuals = make_sources()
    specs = [
        ("DEMO-001", "Демо-Фургон 2.0", "А001ДМ77", "DEMO-2.0", "normal", None),
        ("DEMO-002", "Демо-Пикап 2.0", "А002ДМ77", "DEMO-2.0", "anomaly", "F01"),
        ("DEMO-003", "Демо-Фургон 4.0", "А003ДМ77", "DEMO-4.0", "anomaly", "F03"),
        ("DEMO-004", "Демо-Рефрижератор", "А004ДМ77", "DEMO-4.0", "check_failed", None),
        ("DEMO-005", "Демо-Тягач 6.0", "А005ДМ77", "DEMO-6.0", "anomaly", "F07"),
        ("DEMO-006", "Демо-Фургон 2.0", "А006ДМ77", "DEMO-2.0", "normal", None),
        ("DEMO-007", "Демо-Пикап 6.0", "А007ДМ77", "DEMO-6.0", "anomaly", "F11"),
        ("DEMO-008", "Демо-Шасси 4.0", "А008ДМ77", "DEMO-4.0", "none", None),
        ("DEMO-009", "Демо-Фургон 2.0", "А009ДМ77", "DEMO-2.0", "normal", None),
        ("DEMO-010", "Демо-Тягач 6.0", "А010ДМ77", "DEMO-6.0", "anomaly", "F09"),
        ("DEMO-011", "Демо-Шасси 2.0", "А011ДМ77", "DEMO-2.0", "none", None),
        ("DEMO-012", "Демо-Фургон 4.0", "А012ДМ77", "DEMO-4.0", "normal", None),
    ]
    vehicles, diagnoses = [], {}
    for index, spec in enumerate(specs):
        vehicle, diagnosis = make_vehicle(spec, index, sources)
        vehicles.append(vehicle)
        if diagnosis:
            diagnoses[diagnosis["id"]] = diagnosis
    return {
        "vehicles": vehicles, "diagnoses": diagnoses, "sources": sources,
        "manuals": manuals, "calls": make_calls(vehicles),
        "fault_codes": make_fault_codes(sources), "station": make_station(),
    }


def svg_page(title: str, page: int) -> str:
    safe = html.escape(title)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="1200" viewBox="0 0 900 1200">
<rect width="900" height="1200" fill="#ffffff"/>
<rect x="30" y="30" width="840" height="1140" fill="none" stroke="#c7d7f5" stroke-width="4"/>
<text x="60" y="95" font-family="Arial" font-size="26" font-weight="700" fill="#1e3a8a">Песочница · {safe}</text>
<text x="60" y="135" font-family="Arial" font-size="20" fill="#475569">Демонстрационная страница {page}. Вымышленные данные.</text>
<rect x="70" y="190" width="760" height="260" rx="16" fill="#eff4ff" stroke="#1e40af" stroke-width="3"/>
<text x="100" y="245" font-family="Arial" font-size="22" fill="#1e3a8a">Схема узла DEMO-{page:02d}</text>
<circle cx="220" cy="360" r="55" fill="#dbeafe" stroke="#1e40af" stroke-width="4"/>
<circle cx="450" cy="360" r="55" fill="#dbeafe" stroke="#1e40af" stroke-width="4"/>
<circle cx="680" cy="360" r="55" fill="#dbeafe" stroke="#1e40af" stroke-width="4"/>
<path d="M275 360 H395 M505 360 H625" stroke="#1e40af" stroke-width="6" marker-end="url(#a)"/>
<defs><marker id="a" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0L8 4L0 8z" fill="#1e40af"/></marker></defs>
<text x="70" y="530" font-family="Arial" font-size="20" fill="#0f172a">1. Проверить крепёж и люфт.</text>
<text x="70" y="575" font-family="Arial" font-size="20" fill="#0f172a">2. Замерить контрольный параметр.</text>
<text x="70" y="620" font-family="Arial" font-size="20" fill="#0f172a">3. Сверить с таблицей демо-норм.</text>
<rect x="70" y="690" width="760" height="180" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="2"/>
<text x="95" y="740" font-family="Arial" font-size="20" fill="#334155">Контрольная точка</text>
<text x="95" y="785" font-family="Arial" font-size="28" font-weight="700" fill="#1e40af">DEMO-{page:02d} · {page + 1},5 ед.</text>
<text x="70" y="930" font-family="Arial" font-size="18" fill="#64748b">Источник: демонстрационное руководство. Не является реальным нормативом.</text>
</svg>'''


def build(out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "static").mkdir(exist_ok=True)
    (out / "demo-pages").mkdir(exist_ok=True)
    (out / "demo").mkdir(exist_ok=True)
    (out / "static" / "app.css").write_bytes((ROOT / "web" / "static" / "app.css").read_bytes())
    shutil.copy2(ASSETS / "demo-api.js", out / "demo-api.js")
    data = demo_data()
    (out / "demo-data.js").write_text(
        "window.DEMO_DATA = " + json.dumps(data, ensure_ascii=False, indent=1) + ";\n",
        encoding="utf-8")
    # SVG pages
    for sid, source in data["sources"].items():
        for page in source["pages"]:
            (out / "demo-pages" / f"{sid}-{page['page']}.svg").write_text(
                svg_page(source["title"], page["page"]), encoding="utf-8")
    # xlsx
    try:
        from openpyxl import Workbook
        wb = Workbook(); ws = wb.active; ws.title = "Демо-вызовы"
        ws.append(["ts", "vehicle_id", "step", "model", "input_tokens", "output_tokens", "cost_rub", "saved_rub", "cached"])
        for call in data["calls"]:
            ws.append([call["ts"], call["vehicle_id"], call["step"], call["model"],
                       call["input_tokens"], call["output_tokens"], call["cost_rub"],
                       call["saved_rub"], "да" if call["cached_response"] else "нет"])
        wb.save(out / "demo" / "economics.xlsx")
    except Exception as exc:
        (out / "demo" / "economics.xlsx").write_text(
            "xlsx не сгенерирован: " + str(exc), encoding="utf-8")
    # app.html
    page = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    page = page.replace("<title>Цифровой механик</title>", "<title>Песочница · Цифровой механик</title>")
    page = page.replace("const S = {mode: localStorage.getItem('dm_mode') || ''", "const S = {mode: 'demo'")
    page = page.replace("readerView: localStorage.getItem('dm_reader_view') || ''", "readerView: ''")
    page = page.replace("readerZoom: Number(localStorage.getItem('dm_reader_zoom') || 100)", "readerZoom: 100")
    page = page.replace("S.mode = mode; localStorage.setItem('dm_mode', mode); go('#/fleet');", "S.mode = 'demo'; go('#/fleet');")
    page = page.replace("S.readerView=view; localStorage.setItem('dm_reader_view', view); render();", "S.readerView=view; render();")
    page = page.replace("S.readerZoom=Number(zoom)||100; localStorage.setItem('dm_reader_zoom', String(S.readerZoom)); render();", "S.readerZoom=Number(zoom)||100; render();")
    page = page.replace(
        "const pageImageUrl = (sid, page, variant='full') =>\n  `/api/sources/${encodeURIComponent(sid)}/pages/${page}/image?variant=${variant}`;",
        "const pageImageUrl = (sid, page, variant='full') =>\n  `demo-pages/${encodeURIComponent(sid)}-${page}.svg`;")
    page = page.replace("href=\"/api/economics/export.xlsx\"", "href=\"demo/economics.xlsx\"")
    page = page.replace("<script>\nconst S =", "<script src=\"demo-data.js\"></script>\n<script src=\"demo-api.js\"></script>\n<script>\nconst S =")
    page = page.replace("</head>", "<style>.sandbox-badge{position:fixed;left:12px;bottom:12px;z-index:90;background:#0f172a;color:#fff;border-radius:999px;padding:8px 14px;font:600 15px/1.2 system-ui;box-shadow:0 8px 24px rgba(15,23,42,.25)}</style></head>")
    page = page.replace("<body>", "<body>\n<div class=\"sandbox-badge\">Песочница · вымышленные данные</div>")
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "README.md").write_text(
        "# Песочница «Цифровой механик»\n\n"
        "Статическая демонстрация всего интерфейса на вымышленных данных.\n\n"
        "- Нет Python, LLM, БД и внешних сервисов.\n"
        "- Нет localStorage: состояние живёт до перезагрузки страницы.\n"
        "- API перехватывается в браузере (`demo-api.js`).\n"
        "- Документы и страницы — синтетические SVG.\n\n"
        "## Запуск\n\n"
        "Любой статический сервер из этой папки:\n\n"
        "```bash\npython3 -m http.server 8080\n```\n\n"
        "Откройте `http://127.0.0.1:8080/`.\n\n"
        "## Хостинг\n\n"
        "Залейте содержимое папки в корень статического сайта. Маршруты хеш-овые "
        "(`#/fleet`, `#/vehicle/...`), серверный fallback не нужен.\n\n"
        "Все данные вымышлены и не являются нормативами или реальными документами.\n",
        encoding="utf-8")
    print(f"Песочница собрана: {out}")
    print(f"машин: {len(data['vehicles'])}, диагнозов: {len(data['diagnoses'])}, "
          f"источников: {len(data['sources'])}, вызовов: {len(data['calls'])}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Собрать статическую песочницу")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    build(pathlib.Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
