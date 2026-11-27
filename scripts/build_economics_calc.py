"""Заполняет шаблон «ИИкузница — калькулятор экономики решения» по логам.

Берёт агрегаты из `logs/llm_calls*.jsonl`, пересчитывает токены и стоимость
по `config/tariffs.yaml` и кладёт заполненную копию в
`docs/economics-calculation.xlsx`.

Шаблон остаётся в `../materials/` и не меняется.
"""
from __future__ import annotations

import json
import pathlib
import statistics
from collections import Counter

import yaml
from openpyxl import load_workbook

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE = ROOT.parent / "materials" / "ИИкузница — калькулятор экономики решения.xlsx"
OUTPUT = ROOT / "docs" / "economics-calculation.xlsx"

# Один запрос = полный сценарий мастера. Диагностика и чек-лист — по одному
# вызову; вопрос в чате — один; вопрос с инструментами — в среднем 2,54
# вызова на запрос (71 вызов агента на 28 LLM-запросов по журналу сервера).
CALLS_PER_REQUEST = {
    "diagnose": 1.0,
    "checks": 1.0,
    "chat": 1.0,
    "agent": 2.54,
}

LABELS = {
    "diagnose": "Диагностика (объяснение по нормативам)",
    "checks": "Чек-лист (формулировка пунктов)",
    "chat": "Короткий ответ в чате",
    "agent": "Вопрос с инструментами (tool calling)",
}

ORDER = ["diagnose", "checks", "chat", "agent"]


def _rub(value: float, digits: int = 2) -> str:
    """Рубли в русской записи: пробел между тысячами, запятая в дробной части."""
    text = f"{value:,.{digits}f}"
    return text.replace(",", " ").replace(".", ",")


def _rows() -> list[dict]:
    records: list[dict] = []
    for path in sorted((ROOT / "logs").glob("llm_calls*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def _tariffs() -> dict:
    with open(ROOT / "config" / "tariffs.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _aggregate(records: list[dict], step: str) -> dict | None:
    paid = [r for r in records if r.get("step") == step and not r.get("cached_response")]
    if not paid:
        return None
    total_in = sum(int(r.get("input_tokens") or 0) for r in paid)
    total_cached = sum(min(int(r.get("cached_tokens") or 0),
                           int(r.get("input_tokens") or 0)) for r in paid)
    total_out = sum(int(r.get("output_tokens") or 0) for r in paid)
    total_cost = sum(float(r.get("cost_rub") or 0) for r in paid)
    return {
        "calls": len(paid),
        "input": total_in / len(paid),
        "output": total_out / len(paid),
        "cached_tokens": total_cached,
        "input_tokens": total_in,
        "cost_per_call": total_cost / len(paid),
        "model": Counter(r.get("model") or "?" for r in paid).most_common(1)[0][0],
    }


def main() -> None:
    records = _rows()
    if not records:
        raise SystemExit("нет журнала logs/llm_calls*.jsonl")
    if not TEMPLATE.exists():
        raise SystemExit(f"нет шаблона: {TEMPLATE}")

    tariffs = _tariffs()
    llm = tariffs.get("llm") or {}
    vat = 1.2 if tariffs.get("vat_included") else 1.0
    price_in = float(llm.get("input_per_1k") or 0) * 1000 / vat
    price_out = float(llm.get("output_per_1k") or 0) * 1000 / vat
    price_cached = float(llm.get("cached_input_per_1k") or 0) * 1000 / vat

    wb = load_workbook(TEMPLATE)
    ws = wb["Расчёт"]

    total = 0.0
    filled = 0
    for offset, step in enumerate(ORDER):
        data = _aggregate(records, step)
        if not data:
            continue
        row = 9 + offset
        cached = data["cached_tokens"]
        fresh = max(data["input_tokens"] - cached, 0)
        effective_in = 0.0
        if data["input_tokens"]:
            effective_in = (fresh * price_in + cached * price_cached) / data["input_tokens"]

        ws.cell(row, 1, LABELS[step])
        ws.cell(row, 2, data["model"])
        ws.cell(row, 3, CALLS_PER_REQUEST.get(step, 1.0))
        ws.cell(row, 4, round(data["input"]))
        ws.cell(row, 5, round(data["output"]))
        ws.cell(row, 6, round(effective_in, 2))
        ws.cell(row, 7, round(price_out, 2))
        ws.cell(row, 8, "₽")

        cost = CALLS_PER_REQUEST.get(step, 1.0) * (
            data["input"] * effective_in + data["output"] * price_out
        ) / 1_000_000
        total += cost
        filled += 1

    paid = [r for r in records if not r.get("cached_response")]
    cached_calls = len(records) - len(paid)
    spent = sum(float(r.get("cost_rub") or 0) for r in records)
    saved = sum(float(r.get("saved_rub") or 0) for r in records)
    base = total
    for step in ("chat", "agent"):
        data = _aggregate(records, step)
        if not data:
            continue
        cached = data["cached_tokens"]
        fresh = max(data["input_tokens"] - cached, 0)
        effective_in = ((fresh * price_in + cached * price_cached) / data["input_tokens"]
                        if data["input_tokens"] else 0)
        base -= CALLS_PER_REQUEST.get(step, 1.0) * (
            data["input"] * effective_in + data["output"] * price_out
        ) / 1_000_000

    ws["A17"] = (
        "1 запрос = полный сценарий мастера: диагностика + чек-лист + короткий вопрос + "
        "вопрос с инструментами (2,5 вызова). Базовая проверка без вопросов — "
        f"{_rub(base)} ₽ без НДС ({_rub(base * 1.2)} ₽ с НДС)."
    )
    ws["A18"] = (
        f"Цена входа — эффективная: {_rub(price_in, 0)} ₽/1 млн за новые токены и "
        f"{_rub(price_cached, 1)} ₽/1 млн за кэшированные (тариф с НДС 300/75, пересчёт ÷1,2). "
        f"По логам: {len(records)} вызовов, {len(paid)} платных, {_rub(spent)} ₽ с НДС; "
        f"кэш сэкономил {_rub(saved)} ₽ ({saved / (spent + saved) * 100:.0f}%)."
    )
    ws["A19"] = (
        f"Модель {_aggregate(records, 'agent')['model']}, тарифы Yandex AI Studio "
        f"({tariffs.get('version', '?')}). OCR, эмбеддинги и STT/TTS на станции "
        "не тарифицируются как внешние API."
    )
    for row in (17, 18, 19):
        ws.row_dimensions[row].height = 30

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUTPUT)
    print(f"готово: {OUTPUT}")
    print(f"строк заполнено: {filled}, итого на запрос: {total:.2f} ₽ без НДС, "
          f"{total * 1.2:.2f} ₽ с НДС")


if __name__ == "__main__":
    main()
