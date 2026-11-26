"""Очистка синтетических данных старого контура. Бэкап обязателен."""
from __future__ import annotations

import json
import pathlib
import shutil

from app.core.config import settings
from app.storage import db

LEGACY_VEHICLES = ("veh-001", "veh-002", "veh-kamaz", "veh-man", "veh-fb91dd1e")
LEGACY_DOC_TITLES = ("cummins", "кит", "act-demo", "kamaz_740", "man_d26", "tires_general")


def backup() -> pathlib.Path | None:
    source = settings.data_dir / "app.db"
    if not source.exists():
        return None
    target = settings.data_dir / "app.db.bak"
    shutil.copy2(source, target)
    return target


def main(dry_run: bool = False) -> None:
    db.init()
    print("бэкап:", backup())
    print("до очистки:",
          "ТС", db.one("SELECT COUNT(*) n FROM vehicles")["n"],
          "| сессии", db.one("SELECT COUNT(*) n FROM sessions")["n"],
          "| документы", db.one("SELECT COUNT(*) n FROM documents")["n"],
          "| диагнозы", db.one("SELECT COUNT(*) n FROM diagnoses")["n"],
          "| заявки", db.one("SELECT COUNT(*) n FROM requests")["n"],
          "| тикеты", db.one("SELECT COUNT(*) n FROM tickets")["n"])

    statements = [
        ("DELETE FROM documents WHERE " +
         " OR ".join(["lower(title) LIKE ?"] * len(LEGACY_DOC_TITLES)),
         tuple(f"%{t}%" for t in LEGACY_DOC_TITLES)),
        ("DELETE FROM documents WHERE vehicle_id IN (%s)" % ",".join("?" * len(LEGACY_VEHICLES)),
         LEGACY_VEHICLES),
        ("DELETE FROM diagnoses WHERE vehicle_id IN (%s)" % ",".join("?" * len(LEGACY_VEHICLES)),
         LEGACY_VEHICLES),
        ("DELETE FROM inspections WHERE vehicle_id IN (%s)" % ",".join("?" * len(LEGACY_VEHICLES)),
         LEGACY_VEHICLES),
        ("DELETE FROM requests WHERE vehicle_id IN (%s)" % ",".join("?" * len(LEGACY_VEHICLES)),
         LEGACY_VEHICLES),
        ("DELETE FROM messages WHERE vehicle_id IN (%s)" % ",".join("?" * len(LEGACY_VEHICLES)),
         LEGACY_VEHICLES),
        ("DELETE FROM history WHERE vehicle_id IN (%s)" % ",".join("?" * len(LEGACY_VEHICLES)),
         LEGACY_VEHICLES),
        ("DELETE FROM tickets", ()),
        ("DELETE FROM cases", ()),
        ("DELETE FROM integrations", ()),
        ("DELETE FROM vehicles WHERE id IN (%s)" % ",".join("?" * len(LEGACY_VEHICLES)),
         LEGACY_VEHICLES),
    ]
    for sql, params in statements:
        if dry_run:
            print("DRY:", sql[:80], params)
            continue
        db.execute(sql, params)

    if not dry_run:
        for name in ("index.jsonl", "norms.json", "vectors.jsonl"):
            path = settings.knowledge_dir / name
            if path.exists():
                path.unlink()
                print("удалён", name)
        sources = settings.knowledge_dir / "sources"
        has_docs = db.one("SELECT COUNT(*) n FROM documents WHERE vehicle_id<>''")
        if sources.exists() and not (has_docs and has_docs["n"]):
            shutil.rmtree(sources)
            print("удалена папка sources (легитимных загрузок нет)")

    print("после очистки:",
          "ТС", db.one("SELECT COUNT(*) n FROM vehicles")["n"],
          "| сессии", db.one("SELECT COUNT(*) n FROM sessions")["n"],
          "| документы", db.one("SELECT COUNT(*) n FROM documents")["n"],
          "| диагнозы", db.one("SELECT COUNT(*) n FROM diagnoses")["n"],
          "| заявки", db.one("SELECT COUNT(*) n FROM requests")["n"],
          "| тикеты", db.one("SELECT COUNT(*) n FROM tickets")["n"],
          "| мануалы", db.one("SELECT COUNT(*) n FROM manuals")["n"])


if __name__ == "__main__":
    import sys

    main(dry_run="--dry-run" in sys.argv)
