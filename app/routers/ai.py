"""/api/ai — AI Architect (Claude, structured layouts) and AI Remont (image-edit provider)."""

import logging
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from ..ai import architect, errors, images
from ..ai.errors import AiError
from ..ai.ratelimit import TokenBucket, retry_after_header
from ..ai.schemas import MAX_NOTES, ArchitectRequest, ArchitectResponse, RemontResponse, RemontStyle
from ..config import get_settings

log = logging.getLogger("usta360.ai")
router = APIRouter()

MAX_IMAGE_BYTES = 8 * 1024 * 1024
architect_limiter = TokenBucket(capacity=5, per_seconds=600)
remont_limiter = TokenBucket(capacity=4, per_seconds=600)

_MAGIC = {b"\xff\xd8\xff": "image/jpeg", b"\x89PNG\r\n\x1a\n": "image/png"}


def _sniff(data: bytes) -> str | None:
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next((mime for magic, mime in _MAGIC.items() if data.startswith(magic)), None)


def _client_key(request: Request) -> str:
    # shortcut: direct client IP only; read X-Forwarded-For once the backend sits behind a trusted proxy.
    return request.client.host if request.client else "unknown"


def _limit(bucket: TokenBucket, request: Request) -> None:
    wait = bucket.take(_client_key(request))
    if wait > 0:
        raise HTTPException(429, detail=errors.RATE_LIMITED, headers=retry_after_header(wait))


def _http(e: AiError) -> HTTPException:
    log.warning("ai error %s (%s) %s", e.code, e.status, e.log_detail)
    return HTTPException(e.status, detail=e.code)


@router.get("/status")
def status() -> dict[str, object]:
    """Which AI features are configured (booleans only)."""
    return {"module": "ai", "architect": architect.is_configured(), "remont": images.is_configured()}


@router.post("/architect", response_model=ArchitectResponse)
async def create_architect(body: ArchitectRequest, request: Request) -> ArchitectResponse:
    if not architect.is_configured():
        raise HTTPException(503, detail=errors.NOT_CONFIGURED)
    _limit(architect_limiter, request)
    try:
        return await architect.generate(body)
    except AiError as e:
        raise _http(e) from e


@router.post("/remont", response_model=RemontResponse)
async def create_remont(
    request: Request,
    image: Annotated[UploadFile, File()],
    style: Annotated[RemontStyle, Form()],
    notes: Annotated[str, Form(max_length=MAX_NOTES)] = "",
    variants: Annotated[int, Form(ge=1, le=4)] = 2,
) -> RemontResponse:
    if not images.is_configured():
        raise HTTPException(503, detail=errors.IMAGE_NOT_CONFIGURED)
    data = await image.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, detail="image too large (max 8 MB)")
    mime = _sniff(data)
    if mime is None:
        raise HTTPException(415, detail=errors.BAD_IMAGE)
    _limit(remont_limiter, request)
    try:
        return await images.redesign(data, mime, style, notes, variants)
    except AiError as e:
        raise _http(e) from e
