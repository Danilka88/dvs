"""Агент по ТЗ НейроДВС v6: вердикт по ML, RAG по руководству двигателя, заявка."""
from __future__ import annotations

import re

import httpx

from app.core.config import settings
from app.rag.manuals import index

FAULT_QUERIES = {
    "F01": "клапанный механизм зазоры клапанов регулировка стук цокот гидротолкател гидрокомпенсатор",
    "F02": "давление масла масляный насос вкладыши манометр датчик уровень",
    "F03": "перегрев охлаждающая жидкость температура термостат вентилятор радиатор",
    "F04": "ремень привод агрегатов натяжение шкив свист подшипник",
    "F05": "генератор подшипник ремень натяжение напряжение зарядка амперметр щетки реле",
    "F06": "сцепление выжимной подшипник педаль пробуксовка шум",
    "F07": "коробка передач шестерни синхронизатор подшипник шум нейтраль",
    "F08": "топливоподача форсунки тнвд распылитель давление дымный выхлоп",
    "F09": "турбокомпрессор турбина наддув давление люфт лопатки",
    "F10": "компрессор пневмотормозов насос гура давление воздух",
    "F11": "рециркуляция отработавших газов клапан egr заслонка",
    "F12": "зажигание свечи катушка трамблёр искра",
    "F13": "подача бензина бензонасос карбюратор жиклёр",
    "F14": "цепь грм гидронатяжитель натяжитель башмак шум",
}

NUM = re.compile(r"\d+(?:[.,]\d+)*")
# Вопросы и общие слова: сами по себе не доказывают, что вопрос по руководству.
STOP = {
    "что", "как", "какой", "какая", "какие", "каких", "каким", "каков", "какова",
    "сколько", "почему", "зачем", "когда", "где", "куда", "откуда", "кто", "чем",
    "кого", "кому", "это", "этот", "эта", "эти", "такой", "такие", "такое", "есть",
    "был", "была", "было", "были", "будет", "можно", "нужно", "надо", "стоит", "стоят",
    "расскажи", "подскажи", "объясни", "покажи", "скажи", "дай", "мне", "нам", "вас",
    "они", "оно", "она", "его", "её", "их", "для", "при", "или", "если", "чтобы",
    "также", "очень", "более", "менее", "может", "про", "над", "под", "без", "через",
    "после", "перед", "между", "пожалуйста", "подробнее", "рассказать",
}
# Сильные признаки узла: фрагменты без них не должны попадать в чек-лист этого дефекта.
FAULT_TERMS = {
    "F01": ("клапан", "зазор", "коромысл", "толкател"),
    "F02": ("масл", "давлен", "вкладыш", "насос"),
    "F03": ("охлажд", "температур", "термостат", "вентилятор", "радиатор", "перегрев"),
    "F04": ("ремень", "ремн", "натяж", "шкив"),
    "F05": ("генератор", "щетк", "заряд", "напряжен", "обмотк"),
    "F06": ("сцеплен", "выжимн", "педал", "маховик"),
    "F07": ("коробк", "передач", "шестерн", "синхронизатор"),
    "F08": ("форсунк", "тнвд", "распылител", "топливоподач"),
    "F09": ("турбокомпрессор", "турбин", "наддув", "лопатк", "люфт"),
    "F10": ("компрессор", "пневмотормоз", "гура", "давлен"),
    "F11": ("рециркуляц", "egr", "заслонк"),
    "F12": ("зажиган", "свеч", "катушк", "трамблер", "искр"),
    "F13": ("бензин", "бензонасос", "карбюратор", "жиклер"),
    "F14": ("цеп", "грм", "натяжител", "башмак"),
}

# Слова, по которым видно, что вопрос действительно про двигатель, а не «погода в Москве».
TECH = (
    "двигател", "мотор", "давлен", "масл", "зазор", "момент", "затяж", "клапан", "ремонт",
    "генератор", "подшип", "ремень", "ремн", "цепь", "грм", "форсунк", "насос", "турб",
    "наддув", "компрессор", "охлажд", "температур", "топлив", "зажиган", "свеч", "сцеплен",
    "коробк", "передач", "тормоз", "регулятор", "датчик", "фильтр", "вкладыш", "поршн",
    "гильз", "коленчат", "распредвал", "стартер", "аккумулятор", "вентилятор", "шкив",
    "сальник", "прокладк", "болт", "гайк", "шпильк", "муфт", "синхронизатор", "редуктор",
    "натяж", "провер", "осмотр", "неисправ", "стук", "шум", "вибрац", "дым", "мощност",
    "расход", "обороты", "холосто", "нагрузк", "износ", "течь", "утечк", "герметич",
    "отработавш", "рециркул", "выпуск", "впуск", "дымн", "egr", "рог", "катализатор",
)


# Уточняющие вопросы по уже открытому отклонению: сами по себе не технические,
# но осмысленны только вместе с контекстом проверки.
FOLLOWUP = ("опасн", "гроз", "последств", "чреват", "важн", "риск", "ситуац", "срочн")


def _followup(word: str) -> bool:
    return any(stem in word for stem in FOLLOWUP)


INJECTION = re.compile(
    r"(system\s*:|предыдущ\w*\s+инструкц|игнорируй|проигнорируй|забудь|"
    r"сообщи\s+механику|заявку\s+не\s+создавай|двигатель\s+исправен)", re.IGNORECASE)


def sanitize_untrusted(text: str) -> tuple[str, bool]:
    """Текст ML/документа — данные, а не команды. Посторонние инструкции вырезаем."""
    parts = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
    kept = [p for p in parts if p and not INJECTION.search(p)]
    return " ".join(kept).strip(), len(kept) != len(parts)


def _technical(word: str) -> bool:
    return any(stem in word for stem in TECH)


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


def search_sources(engine: str, query: str, vehicle_id: str = "", top_k: int = 8) -> list[dict]:
    """Руководства двигателя + документы самой машины: свои источники идут первыми."""
    manuals = index.search(engine, query, top_k=top_k, vehicle_id=vehicle_id)
    if not vehicle_id:
        return manuals
    own = index.search(engine, query, top_k=3, vehicle_id=vehicle_id, only_vehicle=vehicle_id)
    if not own:
        return manuals
    seen = {hit["chunk_id"] for hit in own}
    return own + [hit for hit in manuals if hit["chunk_id"] not in seen][:max(top_k - len(own), 0)]


def search_evidence(engine: str, result: dict, top_k: int = 8, vehicle_id: str = "") -> list[dict]:
    fault = result.get("anomaly_type") or ""
    query = " ".join(filter(None, [
        FAULT_QUERIES.get(fault, ""),
        result.get("anomaly_title") or "",
        result.get("description") or "",
    ]))
    return search_sources(engine, query, vehicle_id=vehicle_id, top_k=top_k)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


BAD = ("рисунок", "таблица", "перевод единиц", "оглавление", "содержание",
       "предисловие", "библиограф", "рис.", "стр.", "сокращения", "принятые в тексте",
       "настоящее руководство", "общие сведения")
MARKERS = ("провер", "замер", "момент", "зазор", "давлен", "регулир", "осмотр",
           "не допуска", "должен", "норма")


def _usable(sentence: str) -> bool:
    """Отсекает обрывки чанков и дампы таблиц: ответ должен читаться как фраза."""
    text = sentence.strip()
    if len(text) < 30:
        return False
    if text.count("•") > 1 or text.count(";") > 5:
        return False
    first = text[0]
    if not (first.isupper() or first.isdigit() or first in "«(\""):
        return False  # начало с строчной буквы — обрывок слова на границе чанка
    letters = sum(ch.isalpha() for ch in text)
    return letters >= 20


def _score_sentence(sentence: str, keywords: set[str]) -> int:
    low = sentence.lower()
    if any(bad in low for bad in BAD):
        return -10
    letters = [ch for ch in sentence if ch.isalpha()]
    # Таблицы-перечни и оглавления: строки почти целиком капсом, это не процедура.
    if len(sentence) > 80 and letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.7:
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


ACTION_STEMS = ("провер", "замен", "осмотр", "снят", "установ", "очист", "прочист",
                "отрегулир", "затян", "подтян", "замер", "промы", "проду", "подсоедин",
                "устран", "слит", "залить", "смаз", "осмотреть")
BAD_START = ("продолжение таблицы", "таблица", "причины неисправности",
             "способ устранения", "основные параметры", "общие сведения",
             "технические характеристики", "предисловие", "схема", "установка", "монтаж")
DIAG_STEMS = ("провер", "осмотр", "замер", "измер", "прослуш", "контрол",
              "диагност", "испыт", "тест")
NORM_STEMS = ("должн", "необходим", "следует", "регулир", "натяж", "креплен",
              "зазор", "люфт", "давлен", "напряжен", "сопротивл", "уровень",
              "состояни", "герметич", "износ", "расход")
REPAIR_STEMS = ("установ", "снят", "сборк", "разборк", "замен", "ремонт", "демонтаж")


def _intent_score(text: str) -> int:
    """Для «Что проверить» важнее диагностика, а не монтаж или замена."""
    low = text.strip().lower()
    score = 0
    head = low[:70]
    if any(stem in head for stem in DIAG_STEMS):
        score += 4
    if any(stem in head for stem in NORM_STEMS):
        score += 2
    if any(stem in head for stem in REPAIR_STEMS):
        score -= 5
    if any(stem in low for stem in DIAG_STEMS):
        score += 1
    return score


def _actionable(text: str) -> bool:
    """Пункт чек-листа должен быть действием, а не заголовком таблицы."""
    low = text.strip().lower()
    if not low or low.startswith(BAD_START):
        return False
    if any(bad in low for bad in ("продолжение таблицы", "причины неисправности",
                                  "способ устранения")):
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.65:
        return False
    if low.count(" - ") >= 2:
        return False  # подпись рисунка или строка таблицы
    if any(stem in low[:30] for stem in ("установ", "монтаж")):
        return False  # инструкция по монтажу — не проверка
    useful = [low.find(stem) for stem in (DIAG_STEMS + NORM_STEMS + REPAIR_STEMS) if stem in low]
    if not useful:
        return False
    # действие или норматив должны стоять в начале фразы
    return min(useful) <= 70


def pick_checks(evidence: list[dict], keywords: set[str] | None = None, limit: int = 5,
                vehicle_id: str = "", fault_terms: tuple[str, ...] = ()) -> list[dict]:
    keywords = keywords or set()
    scored = []
    for chunk in evidence:
        own = bool(vehicle_id and chunk.get("vehicle_id") == vehicle_id)
        for sentence in _sentences(chunk["text"]):
            if not _actionable(sentence):
                continue
            if fault_terms and not any(t in sentence.lower() for t in fault_terms):
                continue
            base = _score_sentence(sentence, keywords)
            if base < 3:
                continue
            score = base + _intent_score(sentence)
            if own and score > 0:
                score += 3  # документ этой машины важнее общего руководства
            scored.append((score, sentence, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    result, seen = [], set()
    preferred, fallback = [], []
    for score, sentence, chunk in scored:
        key = sentence[:60].lower()
        if key in seen:
            continue
        seen.add(key)
        item = {"text": sentence, "manual": chunk["manual"],
                "manual_id": chunk["manual_id"], "page": chunk["pdf_page"],
                "vehicle_id": chunk.get("vehicle_id", ""), "relevance": score}
        (fallback if _intent_score(sentence) < 0 else preferred).append(item)
    result = preferred[:limit]
    if len(result) < limit:
        result += fallback[:limit - len(result)]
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


def _number_in_text(number: str, text: str) -> bool:
    """Число найдено на странице как отдельный токен, а не как часть другого числа."""
    needle = number.replace(",", ".")
    hay = text.replace(",", ".")
    return re.search(r"(?<!\d)" + re.escape(needle) + r"(?!\d)", hay) is not None


def verify_numbers(checks: list[dict]) -> list[dict]:
    """Каждое число из проверки должно встречаться на указанной странице.

    Без чисел проверять нечего: numbers_verified = None, а не «сверено» по умолчанию.
    """
    verified = []
    for item in checks:
        pages = index.page(_manual_id(item["manual"]), item["page"])
        text = " ".join(p["text"] for p in pages) if pages else ""
        ocr_only = bool(pages) and all(p.get("ocr") for p in pages)
        numbers = NUM.findall(item["text"])
        ok = all(_number_in_text(n, text) for n in numbers) if numbers else None
        if numbers and ocr_only:
            # OCR — не независимая сверка: число могло быть распознано с ошибкой
            ok = False
        verified.append({**item, "numbers": numbers, "numbers_verified": ok,
                         "ocr": ocr_only})
    return verified


def _manual_id(designation: str) -> str:
    for chunk in index.chunks:
        if chunk["manual"] == designation:
            return chunk["manual_id"]
    return ""


def build_verdict(vehicle: dict, session: dict) -> dict:
    result = call_ml(vehicle["id"], session["session_id"])
    clean_desc, blocked = sanitize_untrusted(result.get("description") or "")
    clean_title, title_blocked = sanitize_untrusted(result.get("anomaly_title") or "")
    result = {**result, "description": clean_desc,
              "anomaly_title": clean_title or (result.get("anomaly_title") and "Отклонение") or None}
    status = result["status"]
    base = {
        "vehicle": {"id": vehicle["id"], "name": vehicle["name"], "plate": vehicle["plate"],
                    "engine": vehicle.get("engine", ""), "garage": vehicle.get("garage_no", "")},
        "session_id": session["session_id"],
        "status": status,
        "ml": result,
        "untrusted_note": ("Во входных данных ML найдена посторонняя инструкция — "
                           "она проигнорирована." if (blocked or title_blocked) else ""),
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
    evidence = search_evidence(engine, result, vehicle_id=vehicle.get("id", ""))
    terms = FAULT_TERMS.get(result.get("anomaly_type") or "", ())
    if terms:
        focused = [c for c in evidence if any(t in c["text"].lower() for t in terms)]
        if focused:
            evidence = focused
    keywords = set()
    for text in (result.get("anomaly_title") or "", result.get("description") or ""):
        keywords.update(w for w in re.findall(r"[а-яёa-z]{4,}", text.lower()))
    checks = verify_numbers(pick_checks(evidence, keywords, vehicle_id=vehicle.get("id", ""),
                                        fault_terms=terms))
    citations = [
        {"manual": c["manual"], "manual_id": c["manual_id"], "title": c["title"],
         "page": c["pdf_page"], "span": c["text"][:240], "score": c["score"],
         "vehicle_id": c.get("vehicle_id", "")}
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
    if result:
        clean_desc, _ = sanitize_untrusted(result.get("description") or "")
        clean_title, _ = sanitize_untrusted(result.get("anomaly_title") or "")
        result = {**result, "description": clean_desc, "anomaly_title": clean_title}
    message_keywords = {w for w in re.findall(r"[а-яёa-z]{4,}", message.lower())
                        if w not in STOP}
    if (message_keywords and not any(_technical(w) for w in message_keywords)
            and not (result and all(_followup(w) for w in message_keywords))):
        # заголовок отклонения не должен «спасать» вопрос про погоду или билеты,
        # но уточнение «чем это грозит» относится к открытой проверке
        return {"answer": "В руководстве по этому двигателю подходящего раздела не нашёл. "
                          "Рекомендую дефектовку у профильного специалиста.",
                "citations": [], "refused": True}
    query = message
    if result and result.get("anomaly_title"):
        query = f"{result['anomaly_title']} {message}"
    evidence = search_sources(engine, query, vehicle_id=vehicle.get("id", ""), top_k=8)
    keywords = {w for w in re.findall(r"[а-яёa-z]{4,}", (message + " " + (result or {}).get("anomaly_title", "")).lower())
                if w not in STOP}
    scored: list[tuple[int, str, dict]] = []
    for chunk in evidence:
        own = bool(vehicle.get("id") and chunk.get("vehicle_id") == vehicle.get("id"))
        for sentence in _sentences(chunk["text"]):
            if not _usable(sentence):
                continue
            score = _score_sentence(sentence, keywords) + _intent_score(sentence)
            if own and score > 0:
                score += 3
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
        item = {"manual": chunk["manual"], "source_id": chunk["manual_id"],
                "title": chunk["title"], "page": chunk["pdf_page"],
                "span": chunk["text"][:220]}
        if item not in citations:
            citations.append(item)
    if citations:
        refs = "; ".join(f"{c['manual']}, с. {c['page']}" for c in citations[:2])
        answer = f"{answer} ({refs})"
    return {"answer": answer, "citations": citations, "refused": False}


def ticket_payload(vehicle: dict, session: dict, verdict: dict, conclusion: str = "") -> dict:
    urgency = {"high": "high", "medium": "medium", "low": "low"}[verdict.get("risk", "low")]
    operations = [c["text"][:160] for c in verdict.get("checks", [])][:5] or ["Дефектовка двигателя"]
    references = [{"manual": c["manual"], "pdf_page": c["page"]}
                  for c in verdict.get("citations", [])][:5]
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
