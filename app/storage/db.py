"""SQLite-хранилище: машины, документы, осмотры, диагнозы, заявки, обратная связь."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone

from app.core.config import settings

_lock = threading.Lock()
DB_PATH = settings.data_dir / "app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS vehicles (
  id TEXT PRIMARY KEY, name TEXT, plate TEXT, year INTEGER, engine TEXT,
  mileage INTEGER, last_service TEXT, service_interval TEXT, owner TEXT, vin TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, vehicle_id TEXT, session_id TEXT, checked_at TEXT,
  status TEXT, anomaly_type TEXT, anomaly_title TEXT, anomaly_score REAL,
  confidence REAL, signal_quality TEXT, description TEXT, model_version TEXT
);
CREATE TABLE IF NOT EXISTS tickets (
  id TEXT PRIMARY KEY, ticket_id TEXT, vehicle_id TEXT, session_id TEXT,
  payload TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS manuals (
  id TEXT PRIMARY KEY, engine TEXT, title TEXT, designation TEXT,
  pages INTEGER, file TEXT
);
CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY, model TEXT, title TEXT, count INTEGER, note TEXT
);
CREATE TABLE IF NOT EXISTS integrations (
  id TEXT PRIMARY KEY, name TEXT, kind TEXT, status TEXT, last_seen TEXT
);
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, vehicle_id TEXT, source_id TEXT, title TEXT, kind TEXT,
  pages INTEGER, scope TEXT, lang TEXT, status TEXT, translated INTEGER DEFAULT 0,
  checked INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY, vehicle_id TEXT, role TEXT, text TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS history (
  id TEXT PRIMARY KEY, vehicle_id TEXT, date TEXT, text TEXT
);
CREATE TABLE IF NOT EXISTS inspections (
  id TEXT PRIMARY KEY, vehicle_id TEXT, payload TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS diagnoses (
  id TEXT PRIMARY KEY, inspection_id TEXT, vehicle_id TEXT, blocks TEXT,
  created_at TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS requests (
  id TEXT PRIMARY KEY, vehicle_id TEXT, diagnosis_id TEXT, payload TEXT,
  status TEXT, created_at TEXT, sent_at TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
  id TEXT PRIMARY KEY, vehicle_id TEXT, diagnosis_id TEXT, payload TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS inspection_runs (
  id TEXT PRIMARY KEY, vehicle_id TEXT, session_id TEXT, diagnosis_id TEXT,
  mode TEXT, outcome TEXT, duration_ms INTEGER, created_at TEXT
);
CREATE TABLE IF NOT EXISTS inspection_requests (
  id TEXT PRIMARY KEY, vehicle_id TEXT, status TEXT, created_at TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS fault_codes (
  id TEXT PRIMARY KEY, spn INTEGER, fmi INTEGER, code TEXT, title TEXT,
  description TEXT, severity TEXT, actions TEXT, source_id TEXT, page INTEGER,
  engines TEXT, vin_prefixes TEXT, status TEXT, version TEXT, created_at TEXT
);
"""

# Один запуск проверки на машину: двойной клик и две вкладки не должны
# порождать два диагноза по одной и той же записи ML.
inspection_lock = threading.Lock()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def init() -> None:
    with _lock, closing(connect()) as conn:
        conn.executescript(SCHEMA)
        columns = [row[1] for row in conn.execute("PRAGMA table_info(vehicles)")]
        if "vin" not in columns:
            conn.execute("ALTER TABLE vehicles ADD COLUMN vin TEXT")
        if "is_demo" not in columns:
            conn.execute("ALTER TABLE vehicles ADD COLUMN is_demo INTEGER DEFAULT 0")
        for column in ("make", "model", "vehicle_type", "fuel", "garage_no"):
            if column not in columns:
                conn.execute(f"ALTER TABLE vehicles ADD COLUMN {column} TEXT")
        conn.commit()


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def rows(sql: str, params: tuple = ()) -> list[dict]:
    with closing(connect()) as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def one(sql: str, params: tuple = ()) -> dict | None:
    result = rows(sql, params)
    return result[0] if result else None


def execute(sql: str, params: tuple = ()) -> None:
    with _lock, closing(connect()) as conn:
        with conn:
            conn.execute(sql, params)


def save_vehicle(v: dict) -> None:
    execute(
        "INSERT OR REPLACE INTO vehicles (id,name,plate,year,engine,mileage,last_service,service_interval,owner,vin,is_demo,"
        "make,model,vehicle_type,fuel,garage_no) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (v["id"], v.get("name", ""), v.get("plate", ""), v.get("year"), v.get("engine", ""),
         v.get("mileage"), v.get("last_service", ""), v.get("service_interval", ""), v.get("owner", ""),
         v.get("vin", ""), int(v.get("is_demo", 0)),
         v.get("make", ""), v.get("model", ""), v.get("vehicle_type", ""),
         v.get("fuel", ""), v.get("garage_no", "")),
    )


def save_document(d: dict) -> None:
    execute(
        "INSERT OR REPLACE INTO documents (id,vehicle_id,source_id,title,kind,pages,scope,lang,status,translated,checked)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (d["id"], d.get("vehicle_id", ""), d.get("source_id", ""), d.get("title", ""),
         d.get("kind", ""), d.get("pages", 0), d.get("scope", ""), d.get("lang", "RU"),
         d.get("status", ""), int(d.get("translated", 0)), int(d.get("checked", 0))),
    )


def save_diagnosis(diagnosis_id: str, inspection_id: str, vehicle_id: str, blocks: dict) -> None:
    ts = now()
    payload = json.dumps(blocks, ensure_ascii=False)
    # UPDATE-then-INSERT в одной транзакции: два параллельных сохранения не создадут дубль по PK
    with _lock, closing(connect()) as conn:
        with conn:
            updated = conn.execute(
                "UPDATE diagnoses SET blocks=?, updated_at=? WHERE id=?", (payload, ts, diagnosis_id)
            ).rowcount
            if not updated:
                conn.execute(
                    "INSERT INTO diagnoses (id,inspection_id,vehicle_id,blocks,created_at,updated_at)"
                    " VALUES (?,?,?,?,?,?)",
                    (diagnosis_id, inspection_id, vehicle_id, payload, ts, ts),
                )


def get_diagnosis(diagnosis_id: str) -> dict | None:
    row = one("SELECT * FROM diagnoses WHERE id=?", (diagnosis_id,))
    if not row:
        return None
    try:
        blocks = json.loads(row["blocks"] or "{}")
    except (TypeError, ValueError):
        return None  # повреждённый блок диагноза бесполезен — лучше 404, чем 500
    if not isinstance(blocks, dict):
        return None
    row["blocks"] = blocks
    return row


def diagnosis_for_session(vehicle_id: str, session_id: str) -> dict | None:
    """Заключение, уже построенное по этой записи ML (любой режим — демо или боевой)."""
    row = one(
        "SELECT id FROM diagnoses WHERE vehicle_id=? AND inspection_id IN (?,?)"
        " ORDER BY created_at DESC LIMIT 1",
        (vehicle_id, f"v6-{session_id}", f"demo-{session_id}"),
    )
    return get_diagnosis(row["id"]) if row else None


def save_inspection_run(*, vehicle_id: str, session_id: str, diagnosis_id: str,
                        mode: str, outcome: str, duration_ms: int) -> None:
    execute(
        "INSERT INTO inspection_runs (id,vehicle_id,session_id,diagnosis_id,mode,outcome,duration_ms,created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (new_id("run"), vehicle_id, session_id, diagnosis_id, mode, outcome,
         int(duration_ms), now()),
    )


def pending_inspection_request(vehicle_id: str) -> dict | None:
    return one(
        "SELECT * FROM inspection_requests WHERE vehicle_id=? AND status='pending'"
        " ORDER BY created_at DESC LIMIT 1",
        (vehicle_id,),
    )


def create_inspection_request(vehicle_id: str) -> tuple[dict, bool]:
    """Идемпотентно: у машины не может быть двух ожидающих запросов."""
    with inspection_lock:
        existing = pending_inspection_request(vehicle_id)
        if existing:
            return existing, False
        rid, ts = new_id("irq"), now()
        execute(
            "INSERT INTO inspection_requests (id,vehicle_id,status,created_at,updated_at)"
            " VALUES (?,?,?,?,?)",
            (rid, vehicle_id, "pending", ts, ts),
        )
        return {"id": rid, "vehicle_id": vehicle_id, "status": "pending",
                "created_at": ts, "updated_at": ts}, True


def complete_inspection_requests(vehicle_id: str) -> None:
    execute(
        "UPDATE inspection_requests SET status='done', updated_at=?"
        " WHERE vehicle_id=? AND status='pending'",
        (now(), vehicle_id),
    )
