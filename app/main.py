"""HTTP API «Цифрового механика»: сборка приложения и статика."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api import (routes_codes, routes_content, routes_system, routes_vehicles,
                     routes_v6, station)
from app.core.config import settings
from app.storage import db
from mocks import ml as mock_ml, toir as mock_toir

app = FastAPI(title="Цифровой механик", version="0.1.0")
app.include_router(mock_ml.router)
app.include_router(mock_toir.router)
app.include_router(station.router)
app.include_router(routes_system.router)
app.include_router(routes_v6.router)
app.include_router(routes_vehicles.router)
app.include_router(routes_content.router)
app.include_router(routes_codes.router)


@app.exception_handler(mock_toir.LegacyTicket)
async def _legacy_ticket(_request: Request, exc: mock_toir.LegacyTicket):
    return JSONResponse(status_code=418,
                        content={"detail": mock_toir.LEGACY_DETAIL, "legacy_fields": exc.fields})


@app.exception_handler(RequestValidationError)
async def _legacy_ticket_contract(request: Request, exc: RequestValidationError):
    """Старая схема заявки → 418 «чайник», а не обычная 422 по ТЗ v6."""
    if request.url.path.rstrip("/").endswith("/mock/toir/tickets"):
        found = mock_toir.legacy_fields(exc.body)
        if found:
            return JSONResponse(status_code=418,
                                content={"detail": mock_toir.LEGACY_DETAIL, "legacy_fields": found})
    return await request_validation_exception_handler(request, exc)


@app.on_event("startup")
def _startup() -> None:
    db.init()


# ------------------------------------------------------------------ static / app

WEB = settings.root / "web"
DESIGN = settings.root / "design-preview"

if (WEB / "static").exists():
    app.mount("/static", StaticFiles(directory=str(WEB / "static")), name="static")


@app.get("/")
def index() -> RedirectResponse:
    return RedirectResponse("/app")


@app.get("/app")
def live_app() -> FileResponse:
    return FileResponse(WEB / "app.html")


@app.get("/v6")
def v6_app() -> RedirectResponse:
    return RedirectResponse("/app")


if DESIGN.exists():
    app.mount("/design", StaticFiles(directory=str(DESIGN), html=True), name="design")
