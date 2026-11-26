"""Машины, документы, источники и состояние цепочки (legacy-адаптер)."""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import re

from app.core.config import settings
from app.rag import page_images
from app.rag.manuals import index
from app.storage import db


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
    clarify_done = since is not None and any(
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
                          note=(request or {}).get("id", "")))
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
    """Карточка машины: сессии, документы, workflow, заявки."""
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
    except Exception as exc:  # разбор файла не должен ронять API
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


