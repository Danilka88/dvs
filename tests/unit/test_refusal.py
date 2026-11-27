"""Вопрос вне базы — штатный отказ без выдуманных источников."""
from __future__ import annotations

from app.agent import v6


def test_refusal_on_off_topic():
    out = v6.answer_question(
        {"id": "X", "engine": "ЯМЗ-236М2"},
        None,
        "Сколько стоит билет на поезд?",
    )
    assert out["refused"] is True
    assert out["citations"] == []
