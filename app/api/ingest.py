"""Загрузка документов: извлечение текста, нарезка на страницы, индексация."""
from __future__ import annotations

import io
import json
import pathlib
import re

from app.agent import pipeline
from app.core.config import settings
from app.storage import db


def _pdf_pages(data: bytes) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages.append((i, text.strip()))
    return pages


def _text_pages(data: bytes) -> list[tuple[int, str]]:
    text = data.decode("utf-8", errors="replace")
    if "\f" in text:
        return [(i, part.strip()) for i, part in enumerate(text.split("\f"), start=1) if part.strip()]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pages, current, size = [], [], 0
    for p in paragraphs:
        current.append(p)
        size += len(p)
        if size > 1600:
            pages.append(" ".join(current))
            current, size = [], 0
    if current:
        pages.append(" ".join(current))
    return [(i, t) for i, t in enumerate(pages, start=1)]


def add_document(vehicle_id: str, filename: str, data: bytes, title: str = "") -> dict:
    suffix = pathlib.Path(filename).suffix.lower()
    pages = _pdf_pages(data) if suffix == ".pdf" else _text_pages(data)

    doc_id = db.new_id("doc")
    source_id = f"{vehicle_id}-{doc_id}"
    target_dir = settings.knowledge_dir / "sources" / vehicle_id
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / f"{doc_id}{suffix or '.txt'}").write_bytes(data)

    rows = []
    for page_no, text in pages:
        rows.append({
            "chunk_id": f"{source_id}-p{page_no:03d}",
            "source_id": source_id,
            "title": title or filename,
            "pdf_page": page_no,
            "label_page": page_no,
            "section": f"стр. {page_no}",
            "scope": f"vehicle:{vehicle_id}",
            "text": text,
            "bbox": [0.1, 0.15, 0.9, 0.6],
        })
    if rows:
        with open(settings.knowledge_dir / "index.jsonl", "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    db.save_document({
        "id": doc_id, "vehicle_id": vehicle_id, "source_id": source_id,
        "title": title or filename, "kind": suffix.lstrip(".") or "текст",
        "pages": len(pages), "scope": f"vehicle:{vehicle_id}",
        "lang": "RU", "status": "в индексе" if rows else "не распознан",
    })
    pipeline.reset_corpus()
    # старые диагнозы могли ссылаться на прежний текст — помечаем их недействительными
    db.execute("DELETE FROM diagnoses WHERE vehicle_id=?", (vehicle_id,))
    return {"document_id": doc_id, "source_id": source_id, "pages": len(pages),
            "chunks": len(rows), "status": "в индексе" if rows else "не распознан"}
