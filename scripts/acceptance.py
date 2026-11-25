"""Приёмочная проверка без расхода токенов: только детерминированные пути."""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
FAILED: list[str] = []


def call(path: str, data: dict | None = None, method: str | None = None):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(
        BASE + path, data=body,
        headers={"Content-Type": "application/json"},
        method=method or ("POST" if data is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.status, json.load(response)


def check(name: str, condition: bool, detail: str = "") -> None:
    mark = "OK  " if condition else "FAIL"
    print(f"{mark} {name}" + (f" — {detail}" if detail and not condition else ""))
    if not condition:
        FAILED.append(name)


def main() -> int:
    status, health = call("/health")
    check("health 200", status == 200 and health.get("status") == "ok")

    status, caps = call("/api/capabilities")
    keys = {item["key"] for item in caps.get("items", [])}
    check("capabilities", {"llm", "bm25", "vector", "ocr", "vision"} <= keys, str(keys))

    status, vehicles = call("/api/vehicles")
    check("fleet не пуст", status == 200 and vehicles.get("total", 0) >= 1)

    status, demo = call("/api/demo/run", {})
    blocks = demo.get("blocks", {})
    check("demo: диагноз", bool(blocks.get("diagnosis", {}).get("lead")))
    check("demo: причины", len(blocks.get("diagnosis", {}).get("causes", [])) >= 1)
    check("demo: чек-лист", len(blocks.get("checklist", [])) >= 1)
    check("demo: цитаты с страницей",
          all("pdf_page" in c for c in blocks.get("citations", [])) and bool(blocks.get("citations")))
    check("demo: вопросы", len(blocks.get("questions", [])) >= 1)
    check("demo: быстрые действия", len(blocks.get("suggestions", [])) >= 1)
    check("demo: факты", len(blocks.get("facts", [])) >= 1)
    check("demo: случаи", len(blocks.get("cases", [])) >= 1)
    check("demo: трассировка", len(blocks.get("trace", [])) >= 2)
    check("demo не тратит модель", blocks.get("demo") is True)

    citation = blocks["citations"][0]
    status, page = call(f"/api/sources/{citation['source_id']}/pages/{citation['pdf_page']}")
    check("источник открывается", status == 200 and bool(page.get("chunks")))

    status, econ = call("/api/economics")
    check("экономика отвечает", status == 200 and "cost_rub" in econ)

    status, scenarios = call("/api/demo/scenarios")
    check("сценарии демо", status == 200 and len(scenarios.get("items", [])) >= 1)

    print()
    if FAILED:
        print("ПРОВАЛЕНО:", ", ".join(FAILED))
        return 1
    print("Все проверки пройдены")
    return 0


if __name__ == "__main__":
    sys.exit(main())
