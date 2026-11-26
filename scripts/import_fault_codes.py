"""Импорт справочника SPN/FMI из CSV/XLSX.

Ожидаемые колонки:
id, spn, fmi, code, title, description, severity, actions, source_id, page,
engines, vin_prefixes, status, version

engines и vin_prefixes — через «;». Без справочника от заказчика данные не
выдумываются: скрипт только загружает предоставленный файл.
"""
from __future__ import annotations

import argparse
import csv
import pathlib

from app.core.config import settings
from app.storage import db

FIELDS = ("id", "spn", "fmi", "code", "title", "description", "severity",
          "actions", "source_id", "page", "engines", "vin_prefixes", "status", "version")


def _rows(path: pathlib.Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        header = [str(cell or "").strip() for cell in rows[0]]
        return [dict(zip(header, row)) for row in rows[1:]]
    raise SystemExit("поддерживаются CSV и XLSX")


def main() -> int:
    parser = argparse.ArgumentParser(description="Импорт кодов SPN/FMI")
    parser.add_argument("--file", required=True, help="CSV или XLSX")
    parser.add_argument("--replace", action="store_true", help="удалить старый каталог")
    args = parser.parse_args()
    path = pathlib.Path(args.file)
    if not path.is_file():
        print("файл не найден:", path)
        return 1
    db.init()
    rows = _rows(path)
    if args.replace:
        db.execute("DELETE FROM fault_codes")
    saved = 0
    for row in rows:
        code_id = str(row.get("id") or "").strip()
        if not code_id:
            continue
        values = {
            "id": code_id,
            "spn": int(row["spn"]) if str(row.get("spn") or "").strip() else None,
            "fmi": int(row["fmi"]) if str(row.get("fmi") or "").strip() else None,
            "code": str(row.get("code") or "").strip(),
            "title": str(row.get("title") or "").strip(),
            "description": str(row.get("description") or "").strip(),
            "severity": str(row.get("severity") or "").strip(),
            "actions": str(row.get("actions") or "").strip(),
            "source_id": str(row.get("source_id") or "").strip(),
            "page": int(row["page"]) if str(row.get("page") or "").strip() else 0,
            "engines": str(row.get("engines") or "").strip(),
            "vin_prefixes": str(row.get("vin_prefixes") or "").strip(),
            "status": str(row.get("status") or "active").strip(),
            "version": str(row.get("version") or "").strip(),
        }
        db.execute(
            "INSERT OR REPLACE INTO fault_codes (" + ",".join(FIELDS) + ",created_at)"
            " VALUES (" + ",".join("?" * len(FIELDS)) + ",?)",
            tuple(values[field] for field in FIELDS) + (db.now(),),
        )
        saved += 1
    print(f"импортировано: {saved}, файл: {path}, каталог: {settings.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
