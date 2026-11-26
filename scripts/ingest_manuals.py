"""Индексация реальных руководств НейроДВС: страницы PDF → чанки с двигателем."""
from __future__ import annotations

import json
import os
import pathlib
import re

from pypdf import PdfReader

from app.core.config import settings
from app.storage import db

MANUALS = [
    {
        "file": "ЯМЗ_236_руководство по эксплуатации.pdf",
        "id": "yamz236-re",
        "designation": "236-3902150-Б РЭ",
        "title": "ЯМЗ-236М2. Руководство по эксплуатации",
        "engines": ["ЯМЗ-236М2"],
    },
    {
        "file": "ЯМЗ_236_руководство по РЕМОНТУ.pdf",
        "id": "yamz236-rk",
        "designation": "236.01.01 РК",
        "title": "ЯМЗ-236М2. Руководство по ремонту",
        "engines": ["ЯМЗ-236М2"],
    },
    {
        "file": "yamz-536_re_2016.pdf",
        "id": "yamz536-re",
        "designation": "536.3902150 РЭ",
        "title": "ЯМЗ-536. Руководство по эксплуатации",
        "engines": ["ЯМЗ-536"],
    },
    {
        "file": "yamz-536_rk_2013.pdf",
        "id": "yamz536-rk",
        "designation": "536.01.02 РК",
        "title": "ЯМЗ-536. Руководство по ремонту",
        "engines": ["ЯМЗ-536"],
    },
    {
        "file": "zmz-5234_rk_2025.pdf",
        "id": "zmz5234-rk",
        "designation": "ЗМЗ-5234.10 РК",
        "title": "ЗМЗ-5234.10. Руководство по ремонту",
        "engines": ["ЗМЗ-5234.10"],
    },
    {
        "file": "zmz-40904-40905_rk_2025.pdf",
        "id": "zmz409-rk",
        "designation": "ЗМЗ-40904/40905 РЭ",
        "title": "ЗМЗ-40904.10, ЗМЗ-40905.10. Руководство",
        "engines": ["ЗМЗ-40904.10", "ЗМЗ-40905.10"],
    },
]

SENTENCE = re.compile(r"[^.!?]+[.!?]?")


def chunk_page(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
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
    return [p for p in parts if p]


def main() -> None:
    base = pathlib.Path(os.getenv("MANUALS_DIR",
                                  "/Users/danil_ka88/Desktop/AI Forge 2026 /materials/007_хакатон_ИИ"))
    settings.ensure_dirs()
    out = settings.knowledge_dir / "manuals.jsonl"
    db.init()
    total_chunks = 0
    empty_pages = 0
    with open(out, "w", encoding="utf-8") as fh:
        for spec in MANUALS:
            path = base / spec["file"]
            if not path.exists():
                print("НЕТ ФАЙЛА:", path)
                continue
            reader = PdfReader(str(path), strict=False)
            pages = len(reader.pages)
            db.execute("INSERT OR REPLACE INTO manuals (id,engine,title,designation,pages,file)"
                       " VALUES (?,?,?,?,?,?)",
                       (spec["id"], ", ".join(spec["engines"]), spec["title"],
                        spec["designation"], pages, spec["file"]))
            for number, page in enumerate(reader.pages, start=1):
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                if len(text.strip()) < 40:
                    empty_pages += 1
                    continue
                for index, chunk in enumerate(chunk_page(text)):
                    row = {
                        "chunk_id": f"{spec['id']}-p{number:04d}-{index:02d}",
                        "manual_id": spec["id"],
                        "manual": spec["designation"],
                        "title": spec["title"],
                        "engines": spec["engines"],
                        "engine": spec["engines"][0],
                        "pdf_page": number,
                        "text": chunk,
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    total_chunks += 1
            print(f"{spec['file']}: {pages} стр., чанков добавлено")
    print(f"итого чанков: {total_chunks}, пустых страниц: {empty_pages}")


if __name__ == "__main__":
    main()
