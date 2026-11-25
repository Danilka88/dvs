"""Наполнение демо-данными: нормативы, корпус, машина, документы."""
from __future__ import annotations

import json

from app.core.config import settings
from app.storage import db

NORMS = {
    "vibration_mm_s": {"norm_max": 4.5, "warn": 7.1, "unit": "мм/с", "page": 61,
                       "source": "Руководство Cummins ISF 2.8, §3.2"},
    "oil_pressure_kpa": {"min": 250, "max": 450, "unit": "кПа", "page": 96,
                         "source": "Руководство Cummins ISF 2.8, §4.4"},
    "compression_bar": {"min": 22, "max": 26, "spread_max": 2, "unit": "бар", "page": 47,
                        "source": "Руководство Cummins ISF 2.8, §2.1"},
    "belt_deflection_mm": {"min": 8, "max": 10, "unit": "мм", "page": 138,
                           "source": "Руководство Cummins ISF 2.8, §7.2"},
    "bearing_play_mm": {"max": 0.5, "unit": "мм", "page": 142,
                        "source": "Руководство Cummins ISF 2.8, §7.4.2"},
    "torque_nm": {"value": 85, "unit": "Н·м", "page": 142,
                  "source": "Руководство Cummins ISF 2.8, §7.4.2"},
}

CHUNKS = [
    dict(page=61, section="3.2 Вибрационные нормы",
         text="Вибрация двигателя измеряется на холостом ходу и под нагрузкой. Допустимый уровень по ISO 10816 — не более 4,5 мм/с. Значения от 4,5 до 7,1 мм/с требуют наблюдения и проверки опор. Выше 7,1 мм/с эксплуатация не рекомендуется."),
    dict(page=96, section="4.4 Давление масла",
         text="Давление масла на прогретом двигателе на холостом ходу должно быть в пределах 250–450 кПа. Если давление ниже 250 кПа, проверьте уровень масла, состояние маслоприёмника и датчик давления. Работа при давлении ниже 200 кПа запрещена."),
    dict(page=104, section="5.3 Маслоприёмник",
         text="Для осмотра маслоприёмника снимите поддон картера. Сетка маслоприёмника должна быть чистой, без отложений и деформаций. При засорении промойте сетку и замените масло и фильтр."),
    dict(page=118, section="6.1 Патрубок интеркулера",
         text="Осмотрите патрубок интеркулера на трещины и потёртости. Проверьте затяжку хомутов моментом 8–10 Н·м. Трещина патрубка приводит к потере мощности и повышенному расходу топлива."),
    dict(page=138, section="7.2 Ремень генератора",
         text="Прогиб ремня генератора при нажатии должен составлять 8–10 мм. Осмотрите ремень на трещины, расслоение и следы масла. Ослабленный ремень вызывает вибрацию и свист, перетянутый — износ подшипников генератора."),
    dict(page=142, section="7.4.2 Генератор",
         text="Проверьте осевой люфт шкива генератора при снятом ремне. Номинальный люфт не должен превышать 0,5 мм. Радиальный люфт — не более 0,3 мм. Момент затяжки гайки шкива — 85 Н·м. При большем значении подшипник подлежит замене в сборе с передней крышкой."),
    dict(page=150, section="7.5 Подшипник генератора",
         text="Признаки износа подшипника генератора: гул, стук на холодную, люфт шкива, повышенная вибрация. При разрушении подшипника возможны заклинивание генератора и обрыв ремня."),
    dict(page=47, section="2.1 Компрессия",
         text="Компрессия в цилиндрах дизеля Cummins ISF 2.8 должна быть 22–26 бар. Разница между цилиндрами не более 2 бар. Пониженная компрессия указывает на износ поршневых колец или повреждение клапанов."),
    dict(page=212, section="9.1 Регламент ТО",
         text="Интервал технического обслуживания — 15 000 км или один год. В плановое ТО входят замена масла и масляного фильтра, проверка ремня генератора, осмотр патрубков и проверка давления масла."),
    dict(page=230, section="10.2 Датчик давления масла",
         text="При подозрении на неверные показания давления масла проверьте датчик: сравните показания манометра и бортового компьютера. Неисправный датчик может давать как заниженные, так и завышенные значения."),
    dict(page=160, section="8.4 Подушки двигателя",
         text="Износ подушек двигателя проявляется вибрацией на холостом ходу и стуком при трогании. Проверьте целостность резиновых опор и затяжку болтов крепления."),
]

VEHICLE_CHUNKS = [
    dict(page=2, section="Акт ТО 12.03.2025", source="act-2025", kind="vehicle",
         text="Акт ТО от 12.03.2025: замена масла и масляного фильтра, осмотр ремня генератора. Отмечены трещины на ремне, рекомендована замена. Давление масла не проверялось."),
    dict(page=1, section="История работ", source="hist-2025", kind="vehicle",
         text="18.11.2025 выполнена замена ремня генератора, натяжение выставлено 9 мм. Подшипник генератора не проверялся, люфт не измерялся."),
]


def main() -> None:
    settings.ensure_dirs()
    norms_path = settings.knowledge_dir / "norms.json"
    if not norms_path.exists():
        norms_path.write_text(json.dumps(NORMS, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    for i, c in enumerate(CHUNKS, start=1):
        lines.append({
            "chunk_id": f"man-isf28-{c['page']:03d}-{i:02d}",
            "source_id": "cummins-isf28",
            "title": "Руководство Cummins ISF 2.8",
            "pdf_page": c["page"],
            "label_page": c["page"],
            "section": c["section"],
            "scope": "model:gaz/next",
            "text": c["text"],
            "bbox": [0.12, 0.18, 0.88, 0.42],
        })
    for i, c in enumerate(VEHICLE_CHUNKS, start=1):
        lines.append({
            "chunk_id": f"veh-001-{c['source']}-{i:02d}",
            "source_id": c["source"],
            "title": c["section"],
            "pdf_page": c["page"],
            "label_page": c["page"],
            "section": c["section"],
            "scope": "vehicle:veh-001",
            "text": c["text"],
            "bbox": [0.1, 0.2, 0.9, 0.5],
        })
    index = settings.knowledge_dir / "index.jsonl"
    existing = []
    if index.exists():
        for raw in index.read_text(encoding="utf-8").splitlines():
            try:
                existing.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    known = {item["chunk_id"] for item in existing}
    merged = existing + [x for x in lines if x["chunk_id"] not in known]
    index.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in merged) + "\n", encoding="utf-8")

    db.init()
    db.save_vehicle({
        "id": "veh-001", "name": "ГАЗель Next", "plate": "А123ВС77", "year": 2021,
        "engine": "Cummins ISF 2.8", "mileage": 184320, "last_service": "12.03.2025",
        "service_interval": "15 000 км", "owner": "Парк «Северный», участок 2",
        "vin": "X96A31B1M0482146", "is_demo": 1,
    })
    docs = [
        dict(id="doc-act", vehicle_id="veh-001", source_id="act-2025", title="Акт ТО 12.03.2025", kind="акт", pages=4, scope="vehicle:veh-001", status="в индексе"),
        dict(id="doc-scan", vehicle_id="veh-001", source_id="scan-2024", title="Скан ТО 2024", kind="скан", pages=12, scope="vehicle:veh-001", status="в индексе"),
        dict(id="doc-photo", vehicle_id="veh-001", source_id="photo-gen", title="Фото генератора", kind="фото", pages=1, scope="vehicle:veh-001", status="в индексе"),
        dict(id="doc-hist", vehicle_id="veh-001", source_id="hist-2025", title="2 записи истории", kind="история", pages=2, scope="vehicle:veh-001", status="в индексе"),
        dict(id="doc-manual", vehicle_id="", source_id="cummins-isf28", title="Руководство Cummins ISF 2.8", kind="руководство", pages=268, scope="model:gaz/next", status="в индексе"),
        dict(id="doc-manual-zh", vehicle_id="", source_id="cummins-isf28-zh", title="Руководство (кит.)", kind="руководство", pages=312, scope="model:gaz/next", lang="ZH", status="переведено", translated=1, checked=1),
    ]
    for d in docs:
        db.save_document(d)
    for case_id, model, title, count, note in [
        ("case-1", "gaz/next", "трещина патрубка интеркулера", 7, "по модели · 12 машин"),
        ("case-2", "gaz/next", "износ подушки двигателя", 3, "по модели · 12 машин"),
        ("case-3", "gaz/next", "растяжение натяжителя ремня", 2, "по модели · 12 машин"),
    ]:
        db.execute("INSERT OR REPLACE INTO cases (id,model,title,count,note) VALUES (?,?,?,?,?)",
                   (case_id, model, title, count, note))
    for iid, name, kind, status, last_seen in [
        ("int-1", "Каталог запчастей", "MCP", "подключено", "09:12"),
        ("int-2", "Форум по ремонту", "Web", "подключено", "вчера"),
    ]:
        db.execute("INSERT OR REPLACE INTO integrations (id,name,kind,status,last_seen) VALUES (?,?,?,?,?)",
                   (iid, name, kind, status, last_seen))
    for hid, date, text in [
        ("veh-001-hist-1", "12.03.2025", "Акт ТО: масло, фильтр, осмотр ремня генератора — отмечены трещины"),
        ("veh-001-hist-2", "18.11.2025", "Замена ремня генератора, натяжение 9 мм"),
    ]:
        db.execute("INSERT OR REPLACE INTO history (id,vehicle_id,date,text) VALUES (?,?,?,?)",
                   (hid, "veh-001", date, text))
    print(f"seed: {len(lines)} чанков, {len(docs)} документов, машина veh-001")


if __name__ == "__main__":
    main()
