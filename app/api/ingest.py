"""Загрузка документов: извлечение текста, нарезка на страницы, индексация."""
from __future__ import annotations

import hashlib
import io
import json
import pathlib
import re

from app.agent import pipeline
from app.core.config import settings
from app.storage import db

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")
_KEEP_SUFFIXES = {".txt", ".md", ".csv", ".json", ".log"}


class IngestError(ValueError):
    """Файл нельзя прочитать или он не того типа: это ошибка запроса, а не сервера."""


def _safe_component(value: str) -> str:
    """Имя каталога из пользовательского id: без «..», слэшей и прочих сюрпризов."""
    cleaned = _SAFE.sub("_", str(value or "").strip()).strip("._-")
    return cleaned[:64] or "shared"


def _safe_title(filename: str) -> str:
    name = pathlib.Path(str(filename or "").replace("\\", "/")).name.strip()
    return name[:200] or "document.txt"


def _safe_suffix(filename: str) -> str:
    suffix = pathlib.Path(filename).suffix.lower()
    if suffix == ".pdf":
        return ".pdf"
    return suffix if suffix in _KEEP_SUFFIXES else ".txt"


def _chunk_count(source_id: str) -> int:
    path = settings.knowledge_dir / "index.jsonl"
    if not path.exists():
        return 0
    marker = f'"source_id": "{source_id}"'
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return 0
    return sum(1 for line in content.splitlines() if marker in line)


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
    vehicle = _safe_component(vehicle_id)
    name = _safe_title(filename)
    suffix = _safe_suffix(name)
    # id документа выводится из содержимого: повторная загрузка того же файла не плодит дубликаты
    digest = hashlib.sha256(vehicle.encode("utf-8") + b"\0" + data).hexdigest()[:8]
    doc_id = f"doc-{digest}"
    source_id = f"{vehicle}-{doc_id}"

    existing = db.one("SELECT * FROM documents WHERE id=?", (doc_id,))
    if existing:
        return {"document_id": doc_id, "source_id": existing.get("source_id") or source_id,
                "pages": int(existing.get("pages") or 0), "chunks": _chunk_count(source_id),
                "status": existing.get("status") or "в индексе", "duplicate": True}

    if suffix == ".pdf":
        try:
            pages = _pdf_pages(data)
        except ImportError as exc:
            raise IngestError("для разбора PDF нужен пакет pypdf") from exc
        except Exception as exc:
            raise IngestError("не удалось прочитать PDF") from exc
    else:
        pages = _text_pages(data)

    target_dir = settings.knowledge_dir / "sources" / vehicle
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / f"{doc_id}{suffix}").write_bytes(data)

    rows = []
    for page_no, text in pages:
        rows.append({
            "chunk_id": f"{source_id}-p{page_no:03d}",
            "source_id": source_id,
            "title": title or name,
            "pdf_page": page_no,
            "label_page": page_no,
            "section": f"стр. {page_no}",
            "scope": f"vehicle:{vehicle}",
            "text": text,
            # координаты выделения не вычисляются: честнее null, чем прямоугольник-заглушка
            "bbox": None,
        })
    if rows:
        with open(settings.knowledge_dir / "index.jsonl", "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    db.save_document({
        "id": doc_id, "vehicle_id": vehicle, "source_id": source_id,
        "title": title or name, "kind": suffix.lstrip(".") or "текст",
        "pages": len(pages), "scope": f"vehicle:{vehicle}",
        "lang": "RU", "status": "в индексе" if rows else "не распознан",
    })
    pipeline.reset_corpus()
    # старые диагнозы могли ссылаться на прежний текст — помечаем их недействительными
    db.execute("DELETE FROM diagnoses WHERE vehicle_id=?", (vehicle,))
    return {"document_id": doc_id, "source_id": source_id, "pages": len(pages),
            "chunks": len(rows), "status": "в индексе" if rows else "не распознан"}
