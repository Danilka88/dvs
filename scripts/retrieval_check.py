"""Проверка качества поиска: каждая модель цитирует только свою документацию."""
from __future__ import annotations

import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8000"

CASES = [
    ("veh-001", "cummins", ["Руководство Cummins", "Акт ТО", "История работ"]),
    ("veh-kamaz", "kamaz", ["kamaz"]),
    ("veh-man", "man", ["man"]),
]

FOREIGN = ["шин", "протектор"]


def demo(vehicle_id: str) -> dict:
    req = urllib.request.Request(f"{BASE}/api/demo/run?vehicle_id={vehicle_id}", data=b"{}",
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)["blocks"]


def main() -> int:
    failed = 0
    for vehicle_id, label, allowed in CASES:
        try:
            blocks = demo(vehicle_id)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {vehicle_id}: запрос не выполнился — {exc}")
            failed += 1
            continue
        sources = [c["source"] for c in blocks.get("citations", [])]
        bad = [s for s in sources if not any(a.lower() in s.lower() for a in allowed)]
        foreign = [s for s in sources if any(f in s.lower() for f in FOREIGN)]
        status = "OK  " if not bad and not foreign else "FAIL"
        if status == "FAIL":
            failed += 1
        print(f"{status} {vehicle_id} ({label}): источники = {sources}")
        if bad:
            print(f"     лишние источники: {bad}")
        if foreign:
            print(f"     посторонние документы: {foreign}")
    print()
    if failed:
        print(f"провалено: {failed}")
        return 1
    print("поиск цитирует только релевантные документы")
    return 0


if __name__ == "__main__":
    sys.exit(main())
