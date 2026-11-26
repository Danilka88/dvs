"""Индексация реальных руководств НейроДВС: страницы PDF → чанки с двигателем."""
from __future__ import annotations

import json
import os
import pathlib
import re

from pypdf import PdfReader

from app.core.config import settings
from app.ocr import pages as ocr_store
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
        space = text.find(" ", start, start + 40)
        if space > 0:
            start = space + 1  # не начинать фрагмент с середины слова
    return [p for p in parts if p]


def main() -> None:
    # материалы лежат рядом с проектом, а не внутри репозитория; путь можно переопределить
    default_dir = settings.root.parent / "materials" / "007_хакатон_ИИ"
    base = pathlib.Path(os.getenv("MANUALS_DIR", str(default_dir)))
    settings.ensure_dirs()
    available = [spec for spec in MANUALS if (base / spec["file"]).exists()]
    if not available:
        # не затираем рабочий индекс пустым файлом, если PDF не найдены
        print(f"НЕТ PDF в {base} — индекс не изменён")
        return
    out = settings.knowledge_dir / "manuals.jsonl"
    db.init()
    # загруженные пользователем документы машин не теряются при переиндексации
    preserved: list[dict] = []
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("vehicle_id"):
                preserved.append(row)
    stats = {"manuals": [], "chunks": 0, "empty_pages": 0,
             "ocr_pages": 0, "ocr_chunks": 0, "preserved_chunks": len(preserved)}
    total_chunks = 0
    empty_pages = 0
    ocr_page_count = 0
    ocr_chunks = 0
    per_manual: dict[str, int] = {}
    with open(out, "w", encoding="utf-8") as fh:
        for spec in available:
            path = base / spec["file"]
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
                from_ocr = False
                if len(text.strip()) < 40:
                    cached = ocr_store.read_cache(str(spec["id"]), number)
                    if cached:
                        text = cached
                        from_ocr = True
                    else:
                        empty_pages += 1
                        continue
                if from_ocr:
                    ocr_page_count += 1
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
                        "lang": spec.get("lang", "RU"),
                    }
                    if from_ocr:
                        row["ocr"] = True
                        row["ocr_model"] = settings.ocr_model
                        ocr_chunks += 1
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    total_chunks += 1
                    per_manual[spec["id"]] = per_manual.get(spec["id"], 0) + 1
            stats["manuals"].append({
                "id": spec["id"], "file": spec["file"], "title": spec["title"],
                "designation": spec["designation"], "engines": spec["engines"],
                "pages": pages,
            })
            print(f"{spec['file']}: {pages} стр., чанков добавлено")
        for row in preserved:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["chunks"] = total_chunks
    stats["empty_pages"] = empty_pages
    stats["ocr_pages"] = ocr_page_count
    stats["ocr_chunks"] = ocr_chunks
    for item in stats["manuals"]:
        item["chunks"] = per_manual.get(item["id"], 0)
    (settings.knowledge_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"итого чанков: {total_chunks}, пустых страниц: {empty_pages}, "
          f"OCR-страниц: {ocr_page_count}, OCR-чанков: {ocr_chunks}, "
          f"сохранено документов машин: {len(preserved)}")


if __name__ == "__main__":
    main()
