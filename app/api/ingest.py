"""Разбор загруженных документов: текст PDF/страниц для индекса manuals.jsonl."""
from __future__ import annotations

import io
import re


class IngestError(ValueError):
    """Файл нельзя прочитать или он не того типа: это ошибка запроса, а не сервера."""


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
