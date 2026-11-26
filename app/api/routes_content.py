"""HTTP-маршруты приложения."""
from __future__ import annotations

import json
import os
import re
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.agent import pipeline
from app.api import ingest
from app.api import legacy_adapter as legacy
from app.core.config import settings
from app.llm import vision
from app.rag import page_images
from app.storage import db


def _json_dict(value) -> dict:
    """Блоки диагноза из БД: повреждённый JSON не должен ронять список машин."""
    if isinstance(value, dict):
        return value
    try:
        data = json.loads(value) if isinstance(value, str) else {}
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}

router = APIRouter()


# ------------------------------------------------------------------ documents / sources

@router.post("/api/vehicles/{vehicle_id}/documents")
async def upload_document(vehicle_id: str, file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(400, "пустой файл")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"файл больше {settings.max_upload_mb} МБ")
    try:
        result = legacy.add_vehicle_document(vehicle_id, file.filename or "document.txt", data)
    except ingest.IngestError as exc:
        raise HTTPException(400, str(exc))
    if result.get("error"):
        raise HTTPException(404, result["error"])
    return result


@router.delete("/api/vehicles/{vehicle_id}/documents/{doc_id}")
def delete_document(vehicle_id: str, doc_id: str) -> dict:
    result = legacy.delete_vehicle_document(vehicle_id, doc_id)
    if not result:
        raise HTTPException(404, "document not found")
    return result


@router.get("/api/vehicles/{vehicle_id}/diagnosis")
def latest_diagnosis(vehicle_id: str) -> dict:
    row = db.one("SELECT * FROM diagnoses WHERE vehicle_id=? ORDER BY updated_at DESC LIMIT 1", (vehicle_id,))
    if not row:
        raise HTTPException(404, "diagnosis not found")
    row["blocks"] = pipeline.enrich(_json_dict(row["blocks"]), vehicle_id)
    return {"diagnosis_id": row["id"], "vehicle_id": vehicle_id, "blocks": row["blocks"]}


@router.get("/api/documents")
def documents(scope: Optional[str] = None, vehicle_id: str = "") -> dict:
    items = legacy.documents_for(vehicle_id)
    if scope:
        items = [i for i in items if (i.get("scope") or "") == scope]
    return {"items": items}


def _source_content_allowed(request: Request) -> bool:
    """Текст и страницы руководств — только локально (по умолчанию).

    DOCUMENT_ORIGINALS=local — loopback, off — 404, all — явное разрешение.
    """
    policy = (os.getenv("DOCUMENT_ORIGINALS", "local") or "local").strip().lower()
    if policy == "off":
        return False
    if policy == "all":
        return True
    host = (request.client.host if request.client else "") or ""
    return host in {"127.0.0.1", "::1", "localhost", "testclient"}


def _require_source_content(request: Request) -> None:
    if not _source_content_allowed(request):
        raise HTTPException(404, "source not found")


@router.get("/api/sources/{source_id}/pages/{page}")
def source_page(source_id: str, page: int, request: Request) -> dict:
    _require_source_content(request)
    chunks = legacy.source_page(source_id, page)
    total = page_images.page_count(source_id)
    if total and not (1 <= page <= total):
        raise HTTPException(404, "page not found")
    has_images = page_images.pdf_path(source_id) is not None
    if not chunks and not has_images:
        raise HTTPException(404, "page not found")
    return {
        "source_id": source_id, "page": page, "chunks": chunks,
        "page_count": total, "text_available": bool(chunks),
        "image": ({"full": page_images.image_url(source_id, page, "full"),
                   "thumb": page_images.image_url(source_id, page, "thumb")}
                  if has_images else None),
    }


@router.get("/api/sources/{source_id}/pages/{page}/image")
def source_page_image(source_id: str, page: int, request: Request,
                      variant: str = "full"):
    _require_source_content(request)
    if variant not in page_images.VARIANTS:
        raise HTTPException(400, "variant должен быть full или thumb")
    path = page_images.render_page(source_id, page, variant)
    if not path:
        raise HTTPException(404, "page image not found")
    return FileResponse(
        path, media_type="image/webp",
        headers={
            # документы не публикуются: никаких общих кэшей и индексации
            "Cache-Control": "private, no-store",
            "X-Robots-Tag": "noindex, nofollow",
            "Content-Disposition": f'inline; filename="page-{page}.webp"',
        },
    )



# ------------------------------------------------------------------ photo

@router.post("/api/photo")
async def photo(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(400, "пустой файл")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"файл больше {settings.max_upload_mb} МБ")
    content_type = (file.content_type or "").lower()
    if content_type and not content_type.startswith("image/") and content_type != "application/octet-stream":
        raise HTTPException(400, "ожидается изображение")
    description = vision.describe(data)
    if description:
        return {"ok": True, "source": "vision", "analyzed": True, "description": description}
    return {
        "ok": True,
        "source": "demo",
        "analyzed": False,
        "capability": "vision",
        "description": "Фото получено, но разбор не выполнялся: vision-модель в этом окружении "
                       "выключена (см. /api/capabilities). Снимок не анализировался.",
    }


# ------------------------------------------------------------------ chat

class ChatIn(BaseModel):
    vehicle_id: str = "veh-001"
    diagnosis_id: str = ""
    message: str = ""
    demo: bool = False


@router.get("/api/chat/{vehicle_id}")
def chat_history(vehicle_id: str) -> dict:
    return {"items": db.rows("SELECT role, text, created_at FROM messages WHERE vehicle_id=? ORDER BY created_at", (vehicle_id,))}


@router.post("/api/chat")
def chat(payload: ChatIn) -> dict:
    if not payload.message.strip():
        raise HTTPException(400, "пустое сообщение")
    db.execute("INSERT INTO messages (id,vehicle_id,role,text,created_at) VALUES (?,?,?,?,?)",
               (db.new_id("msg"), payload.vehicle_id, "user", payload.message.strip(), db.now()))
    result = legacy.chat_reply(payload.vehicle_id, payload.diagnosis_id, payload.message,
                               demo=payload.demo)
    answer = (result.get("reply") or {}).get("text", "")
    if answer:
        db.execute("INSERT INTO messages (id,vehicle_id,role,text,created_at) VALUES (?,?,?,?,?)",
                   (db.new_id("msg"), payload.vehicle_id, "agent", answer, db.now()))
    return result



@router.get("/api/sources/{source_id}")
def source_outline(source_id: str, request: Request) -> dict:
    _require_source_content(request)
    # реальные руководства и документы машин — из индекса manuals.jsonl
    from app.rag.manuals import index as manual_index
    chunks = [c for c in manual_index.chunks if c["manual_id"] == source_id]
    if not chunks:
        chunks = [c for c in manual_index.chunks if c["manual"] == source_id]
    total_pages = page_images.page_count(source_id)
    has_images = page_images.pdf_path(source_id) is not None
    if chunks:
        seen, pages = set(), []
        for chunk in sorted(chunks, key=lambda c: c["pdf_page"]):
            if chunk["pdf_page"] in seen:
                continue
            seen.add(chunk["pdf_page"])
            raw = (chunk.get("text") or "").strip()
            raw = re.sub(r"^\s*(?:\d{1,4}|[IVXLC]{1,8})\s+", "", raw)
            raw = re.sub(r"^(?:Продолжение таблицы\s*\d*\s*)?(?:Причины неисправности\s*)?"
                         r"(?:Способ устранения\s*)?", "", raw).strip()
            section = raw[:90].strip() or chunk.get("title") or source_id
            pages.append({"page": chunk["pdf_page"], "section": section})
        return {"source_id": source_id, "title": chunks[0].get("title") or source_id,
                "pages": pages, "total": len(pages),
                "page_count": total_pages or max((p["page"] for p in pages), default=0),
                "text_pages": len(pages), "has_images": has_images}
    if has_images and total_pages:
        # скан без текстового слоя: текст пуст, но оригиналы страниц доступны
        row = db.one("SELECT title FROM documents WHERE source_id=?", (source_id,)) \
            or db.one("SELECT title FROM manuals WHERE id=?", (source_id,))
        return {"source_id": source_id, "title": (row or {}).get("title") or source_id,
                "pages": [], "total": 0, "page_count": total_pages,
                "text_pages": 0, "has_images": True}
    # старый демо-корпус: только для записанных примеров
    chunks = [c for c in pipeline.corpus().chunks if c["source_id"] == source_id]
    if not chunks:
        raise HTTPException(404, "source not found")
    chunks.sort(key=lambda c: c["pdf_page"])
    pages = [{"page": c["pdf_page"], "section": c["section"]} for c in chunks]
    title = chunks[0]["title"] if chunks else source_id
    return {"source_id": source_id, "title": title, "pages": pages, "total": len(pages),
            "page_count": total_pages or max((p["page"] for p in pages), default=0),
            "text_pages": len(pages), "has_images": has_images}
