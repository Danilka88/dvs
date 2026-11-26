"""Импорт 50 ТС и 195 проверок из материалов НейроДВС."""
from __future__ import annotations

import json

from app.core.config import settings
from app.storage import db


def main() -> None:
    data = json.loads((settings.root / "data" / "seeds" / "vehicles.json").read_text(encoding="utf-8"))
    db.init()
    vehicles = 0
    sessions = 0
    for v in data["vehicles"]:
        db.save_vehicle({
            "id": v["vehicle_id"],
            "name": " ".join(filter(None, [v.get("make"), v.get("model")])) or v["vehicle_id"],
            "plate": v["vehicle_id"],
            "year": None,
            "engine": v["engine_model"],
            "mileage": None,
            "last_service": "",
            "service_interval": "",
            "owner": f"Гараж {v.get('garage_no','—')}",
            "vin": "",
            "is_demo": 1,
            "make": v["make"],
            "model": v.get("model") or "",
            "vehicle_type": v.get("vehicle_type", ""),
            "fuel": v.get("fuel", ""),
            "garage_no": v.get("garage_no", ""),
        })
        vehicles += 1
        for s in v["sessions"]:
            db.execute(
                "INSERT OR REPLACE INTO sessions (id,vehicle_id,session_id,checked_at,status,"
                "anomaly_type,anomaly_title,anomaly_score,confidence,signal_quality,description,model_version)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"{v['vehicle_id']}-{s['session_id']}", v["vehicle_id"], s["session_id"],
                 s.get("checked_at"), s["status"], s.get("anomaly_type"), s.get("anomaly_title"),
                 s.get("anomaly_score"), s.get("confidence"), s.get("signal_quality"),
                 s.get("description", ""), s.get("model_version", "")),
            )
            sessions += 1
    print(f"импортировано: {vehicles} ТС, {sessions} проверок")


if __name__ == "__main__":
    main()
