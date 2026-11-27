"""Поиск не выходит за пределы двигателя выбранной машины."""
from __future__ import annotations

from collections import Counter

from app.rag import manuals


def _chunk(cid: str, manual_id: str, engine: str, text: str) -> dict:
    return {
        "chunk_id": cid,
        "manual_id": manual_id,
        "manual": manual_id.upper(),
        "title": manual_id,
        "engine": engine,
        "engines": [engine],
        "pdf_page": 1,
        "text": text,
        "_tokens": manuals.tokenize(text),
    }


def test_engine_isolation(monkeypatch):
    idx = manuals.ManualIndex.__new__(manuals.ManualIndex)
    idx.path = None
    idx.chunks = [
        _chunk("y1", "yamz", "ЯМЗ-236М2", "зазор клапанов"),
        _chunk("z1", "zmz", "ЗМЗ-40905.10", "зазор клапанов"),
    ]
    idx.df = Counter()
    idx.avg_len = 1.0

    monkeypatch.setattr(manuals.settings, "hybrid_search", False)
    hits = idx.search("ЯМЗ-236М2", "зазор клапанов")

    assert hits
    assert all(hit["manual_id"] == "yamz" for hit in hits)
