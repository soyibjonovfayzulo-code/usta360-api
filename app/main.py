"""USTA360 FastAPI application: CORS for the Capacitor app, body size limit, health, feature routers."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from . import __version__
from .config import get_settings
from .routers import ai, auth, masters, scan
from .storage import ensure_storage

settings = get_settings()
# uvicorn only configures its own loggers; without this our INFO lines (stage timings, AI fallbacks) are dropped
_app_log = logging.getLogger("usta360")
if not _app_log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s: %(name)s %(message)s"))
    _app_log.addHandler(_handler)
    _app_log.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    ensure_storage()
    yield


app = FastAPI(title="USTA360 API", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)


@app.middleware("http")
async def limit_body_size(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Rejects requests whose declared size exceeds the limit before reading the body."""
    length = request.headers.get("content-length")
    if length is not None:
        try:
            too_big = int(length) > settings.max_upload_bytes
        except ValueError:
            return JSONResponse({"detail": "invalid content-length"}, status_code=400)
        if too_big:
            return JSONResponse({"detail": f"request too large (max {settings.usta_max_upload_mb} MB)"}, status_code=413)
    return await call_next(request)


@app.get("/api/health")
def health() -> dict[str, object]:
    """Liveness + which integrations are configured (booleans only; never secret values)."""
    return {"status": "ok", "version": __version__, "integrations": settings.integrations()}


app.include_router(scan.router, prefix="/api/scan", tags=["scan"])
app.include_router(ai.router, prefix="/api/ai", tags=["ai"])
app.include_router(masters.router, prefix="/api/masters", tags=["masters"])
app.include_router(auth.router, prefix="/api/auth", tags=["auth"])
