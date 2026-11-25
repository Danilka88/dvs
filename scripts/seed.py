"""Наполнение демо-данными: нормативы, корпус, машина, документы."""
from __future__ import annotations

import json

from app.core.config import settings
from app.storage import db

NORMS = {
    "cummins-isf28": {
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
    },
    "kamaz-740": {
        "oil_pressure_kpa": {"min": 100, "max": 550, "unit": "кПа", "page": 2,
                             "source": "КамАЗ-740.30, §4.2"},
        "compression_bar": {"min": 28, "max": 32, "spread_max": 3, "unit": "бар", "page": 1,
                            "source": "КамАЗ-740.30, §2.1"},
        "valve_clearance_intake_mm": {"min": 0.25, "max": 0.30, "unit": "мм", "page": 4,
                                      "source": "КамАЗ-740.30, §6.3"},
        "valve_clearance_exhaust_mm": {"min": 0.35, "max": 0.40, "unit": "мм", "page": 4,
                                       "source": "КамАЗ-740.30, §6.3"},
        "head_torque_nm": {"min": 190, "max": 210, "unit": "Н·м", "page": 5,
                           "source": "КамАЗ-740.30, §8.1"},
    },
    "man-d26": {
        "oil_pressure_bar": {"min": 1.5, "max": 5.5, "unit": "бар", "page": 2,
                             "source": "MAN D26, §3.5"},
        "belt_deflection_mm": {"min": 10, "max": 12, "unit": "мм", "page": 4,
                               "source": "MAN D26, §6.2"},
        "injector_torque_nm": {"value": 30, "unit": "Н·м", "page": 5,
                               "source": "MAN D26, §9.4"},
    },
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

# Документы соседних машин парка: нужны, чтобы проверка поиска
# (`scripts/retrieval_check.py`) работала на чистой базе, а не только на этой машине.
KAMAZ_CHUNKS = [
    dict(page=1, section="2.1 Общие данные КамАЗ-740.30", source="kamaz-740", title="kamaz_740_ru.pdf",
         text="2.1 Общие данные КамАЗ-740.30. Дизель V8 КамАЗ-740.30, рабочий объём 10,85 л. "
              "Порядок работы 1-5-4-2-6-3-7-8. Номинальная частота вращения 1900 об/мин."),
    dict(page=2, section="4.2 Давление масла КамАЗ-740", source="kamaz-740", title="kamaz_740_ru.pdf",
         text="4.2 Давление масла КамАЗ-740. Давление масла в прогретом двигателе: на холостом ходу "
              "не ниже 100 кПа, при номинальной частоте — 400–550 кПа. При падении ниже 100 кПа двигатель заглушить."),
    dict(page=3, section="5.4 Масляный насос и фильтр", source="kamaz-740", title="kamaz_740_ru.pdf",
         text="5.4 Масляный насос и фильтр. Масляный насос шестерёнчатый, с клапаном. Засорение фильтра "
              "вызывает падение давления и рост температуры масла. Фильтр меняется каждое ТО."),
    dict(page=4, section="6.3 Зазоры клапанов", source="kamaz-740", title="kamaz_740_ru.pdf",
         text="6.3 Зазоры клапанов. Тепловые зазоры клапанов на холодном двигателе: впускные 0,25–0,30 мм, "
              "выпускные 0,35–0,40 мм. Регулировка выполняется на холодном двигателе."),
    dict(page=5, section="8.1 Моменты затяжки", source="kamaz-740", title="kamaz_740_ru.pdf",
         text="8.1 Моменты затяжки. Момент затяжки болтов головки цилиндров КамАЗ-740 — 190–210 Н·м "
              "в три приёма. Момент затяжки форсунок — 70–90 Н·м."),
]

MAN_CHUNKS = [
    dict(page=1, section="1.3 Технические данные MAN D26", source="man-d26", title="man_d26_ru.pdf",
         text="1.3 Технические данные MAN D26. Рядный шестицилиндровый дизель MAN D26, объём 12,4 л. "
              "Система впрыска Common Rail, давление в рампе до 1800 бар."),
    dict(page=2, section="3.5 Давление масла MAN D26", source="man-d26", title="man_d26_ru.pdf",
         text="3.5 Давление масла MAN D26. Давление масла на прогретом двигателе: холостой ход не ниже "
              "1,5 бар, при номинальной частоте 4,0–5,5 бар. Аварийный порог — 1,0 бар."),
    dict(page=3, section="4.1 Фильтр и маслоотделитель", source="man-d26", title="man_d26_ru.pdf",
         text="4.1 Фильтр и маслоотделитель. Масляный фильтр меняется каждые 60 000 км. При засорении "
              "растёт перепад давления на фильтре, возможен байпас и ускоренный износ."),
    dict(page=4, section="6.2 Ремень привода агрегатов", source="man-d26", title="man_d26_ru.pdf",
         text="6.2 Ремень привода агрегатов. Натяжение ремня проверяется тензиометром. Прогиб в средней "
              "части — 10–12 мм. Трещины и расслоение — замена."),
    dict(page=5, section="9.4 Форсунки", source="man-d26", title="man_d26_ru.pdf",
         text="9.4 Форсунки. Момент затяжки крепления форсунок — 30 Н·м плюс доворот. При негерметичности "
              "возможен стук и повышенный расход топлива."),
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
            "bbox": None,  # координаты выделения не вычисляются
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
            "bbox": None,  # координаты выделения не вычисляются
        })
    for vehicle_id, docs_chunks in (("veh-kamaz", KAMAZ_CHUNKS), ("veh-man", MAN_CHUNKS)):
        for i, c in enumerate(docs_chunks, start=1):
            lines.append({
                "chunk_id": f"{vehicle_id}-{c['source']}-{i:02d}",
                "source_id": c["source"],
                "title": c["title"],
                "pdf_page": c["page"],
                "label_page": c["page"],
                "section": c["section"],
                "scope": f"vehicle:{vehicle_id}",
                "text": c["text"],
                "bbox": None,  # координаты выделения не вычисляются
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
    # Демо-парк: все записи помечены is_demo, иначе они выглядят как реальные машины
    for vehicle in [
        {"id": "veh-001", "name": "ГАЗель Next", "plate": "А123ВС77", "year": 2021,
         "engine": "Cummins ISF 2.8", "mileage": 184320, "last_service": "12.03.2025",
         "service_interval": "15 000 км", "owner": "Парк «Северный», участок 2",
         "vin": "X96A31B1M0482146", "is_demo": 1},
        {"id": "veh-kamaz", "name": "КамАЗ 5490", "plate": "К777КХ50", "year": 2021,
         "engine": "КамАЗ-740.30", "mileage": 210400, "last_service": "10.10.2026",
         "service_interval": "20 000 км", "owner": "Парк «Северный», участок 1",
         "vin": "", "is_demo": 1},
        {"id": "veh-man", "name": "MAN TGS 26.440", "plate": "М456ОР77", "year": 2020,
         "engine": "MAN D26", "mileage": 312450, "last_service": "01.09.2026",
         "service_interval": "60 000 км", "owner": "Парк «Северный», участок 3",
         "vin": "", "is_demo": 1},
    ]:
        db.save_vehicle(vehicle)
    docs = [
        dict(id="doc-act", vehicle_id="veh-001", source_id="act-2025", title="Акт ТО 12.03.2025", kind="акт", pages=4, scope="vehicle:veh-001", status="в индексе"),
        dict(id="doc-scan", vehicle_id="veh-001", source_id="scan-2024", title="Скан ТО 2024", kind="скан", pages=12, scope="vehicle:veh-001", status="демо · текст не загружен"),
        dict(id="doc-photo", vehicle_id="veh-001", source_id="photo-gen", title="Фото генератора", kind="фото", pages=1, scope="vehicle:veh-001", status="демо · текст не загружен"),
        dict(id="doc-hist", vehicle_id="veh-001", source_id="hist-2025", title="2 записи истории", kind="история", pages=2, scope="vehicle:veh-001", status="в индексе"),
        dict(id="doc-manual", vehicle_id="", source_id="cummins-isf28", title="Руководство Cummins ISF 2.8", kind="руководство", pages=268, scope="model:gaz/next", status="в индексе"),
        dict(id="doc-manual-zh", vehicle_id="", source_id="cummins-isf28-zh", title="Руководство (кит.)", kind="руководство", pages=312, scope="model:gaz/next", lang="ZH", status="демо · текст не загружен"),
        dict(id="doc-kamaz", vehicle_id="veh-kamaz", source_id="kamaz-740", title="kamaz_740_ru.pdf", kind="руководство", pages=5, scope="vehicle:veh-kamaz", status="в индексе"),
        dict(id="doc-man", vehicle_id="veh-man", source_id="man-d26", title="man_d26_ru.pdf", kind="руководство", pages=5, scope="vehicle:veh-man", status="в индексе"),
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
        ("int-1", "Каталог запчастей", "MCP", "демо", "—"),
        ("int-2", "Форум по ремонту", "Web", "демо", "—"),
    ]:
        db.execute("INSERT OR REPLACE INTO integrations (id,name,kind,status,last_seen) VALUES (?,?,?,?,?)",
                   (iid, name, kind, status, last_seen))
    for hid, date, text in [
        ("veh-001-hist-1", "12.03.2025", "Акт ТО: масло, фильтр, осмотр ремня генератора — отмечены трещины"),
        ("veh-001-hist-2", "18.11.2025", "Замена ремня генератора, натяжение 9 мм"),
    ]:
        db.execute("INSERT OR REPLACE INTO history (id,vehicle_id,date,text) VALUES (?,?,?,?)",
                   (hid, "veh-001", date, text))
    print(f"seed: {len(lines)} чанков, {len(docs)} документов, демо-парк из 3 машин (veh-001, veh-kamaz, veh-man)")


if __name__ == "__main__":
    main()
