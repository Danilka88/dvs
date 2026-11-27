"""Число без страницы не считается проверенным."""
from __future__ import annotations

from app.agent import v6


class FakeIndex:
    """Минимальный индекс: одна страница с одним нормативом."""

    chunks = [{"manual": "DEMO-2.0", "manual_id": "demo2"}]

    def page(self, manual_id: str, page: int) -> list[dict]:
        if manual_id == "demo2" and page == 5:
            return [{"text": "Зазор клапанов 0,20–0,30 мм."}]
        return []


def test_number_found_on_page(monkeypatch):
    monkeypatch.setattr(v6, "index", FakeIndex())
    out = v6.verify_numbers([
        {"manual": "DEMO-2.0", "page": 5, "text": "Проверить зазор 0,20–0,30 мм"}
    ])
    assert out[0]["numbers_verified"] is True


def test_number_missing_on_page(monkeypatch):
    monkeypatch.setattr(v6, "index", FakeIndex())
    out = v6.verify_numbers([
        {"manual": "DEMO-2.0", "page": 5, "text": "Проверить зазор 0,60 мм"}
    ])
    assert out[0]["numbers_verified"] is False


def test_no_numbers_is_none(monkeypatch):
    monkeypatch.setattr(v6, "index", FakeIndex())
    out = v6.verify_numbers([
        {"manual": "DEMO-2.0", "page": 5, "text": "Осмотреть крышку клапанов"}
    ])
    assert out[0]["numbers"] == []
    assert out[0]["numbers_verified"] is None
