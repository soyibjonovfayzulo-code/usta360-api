"""AI Remont image editing. One real adapter (OpenAI Images edit API via httpx); add others to PROVIDERS."""

import asyncio
import base64
import logging
from collections.abc import Awaitable, Callable

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import BACKEND_DIR, get_settings
from . import errors, gemini
from .errors import AiError
from .schemas import RemontResponse, RemontStyle, RemontVariant

log = logging.getLogger("usta360.ai")

TIMEOUT_S = 180.0
OPENAI_DEFAULT_MODEL = "gpt-image-2"

STYLE_PROMPTS: dict[str, str] = {
    "modern": "a modern interior: clean lines, neutral walls with one accent color, integrated lighting, contemporary furniture",
    "minimalism": "a minimalist interior: very few objects, hidden storage, white and light grey surfaces, natural light",
    "classic": "a classic interior: moldings, symmetric layout, warm wood, elegant traditional furniture and chandelier",
    "loft": "an industrial loft interior: exposed brick or concrete textures, black metal details, open shelving, Edison lamps",
    "scandinavian": "a Scandinavian interior: light oak, white walls, cozy textiles, plants, simple functional furniture",
    "national": "an interior with Uzbek national motifs: carved wood details, ganch (carved plaster) ornaments, suzani textiles, warm earthy colors",
    "economy": "a budget-friendly renovation: affordable paint, laminate flooring, simple durable furniture, practical lighting",
    "luxury": "a luxury interior: marble, brass accents, premium fabrics, designer lighting, refined custom furniture",
}


class ImageSettings(BaseSettings):
    """IMAGE_PROVIDER / IMAGE_MODEL from backend/.env (IMAGE_API_URL / IMAGE_API_KEY come from core config)."""

    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore")
    image_provider: str = ""  # empty: "openai" when IMAGE_API_URL is set, else free "gemini"
    image_model: str = ""


def build_prompt(style: RemontStyle, notes: str) -> str:
    base = (
        "Redesign the room in this photo as " + STYLE_PROMPTS[style] + ". Keep the same room geometry, camera angle, "
        "walls, windows and doors in the same places; change only finishes, furniture, decor and lighting. "
        "Photorealistic interior photograph."
    )
    clean = " ".join(notes.split())
    return f"{base} Homeowner wishes: {clean}" if clean else base


async def _openai_edit(image: bytes, mime: str, prompt: str, n: int, client: httpx.AsyncClient) -> list[RemontVariant]:
    s, extra = get_settings(), ImageSettings()
    data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    body = {
        "model": extra.image_model.strip() or OPENAI_DEFAULT_MODEL,
        "images": [{"image_url": data_url}],
        "prompt": prompt,
        "n": n,
        "size": "auto",
        "quality": "medium",
        "output_format": "jpeg",
        "output_compression": 85,
    }
    res = await client.post(
        s.image_api_url.strip(),
        json=body,
        headers={"Authorization": f"Bearer {s.image_api_key}"},
        timeout=TIMEOUT_S,
    )
    if res.status_code in (401, 403, 404):
        raise AiError(503, errors.IMAGE_NOT_CONFIGURED, f"image provider status {res.status_code}")
    if res.status_code == 429 or res.status_code >= 500:
        raise AiError(503, errors.BUSY, f"image provider status {res.status_code}")
    if res.status_code == 400:
        raise AiError(422, errors.REFUSED, "image provider rejected the request (400)")
    if res.status_code >= 300:
        raise AiError(502, errors.UPSTREAM, f"image provider status {res.status_code}")
    try:
        items = res.json()["data"]
        variants = [RemontVariant(mime="image/jpeg", data_base64=str(it["b64_json"])) for it in items if it.get("b64_json")]
    except (ValueError, KeyError, TypeError) as e:
        raise AiError(502, errors.UPSTREAM, "image provider returned unexpected JSON") from e
    if not variants:
        raise AiError(502, errors.UPSTREAM, "image provider returned no images")
    return variants


async def _gemini_one(image: bytes, mime: str, prompt: str, client: httpx.AsyncClient) -> RemontVariant:
    body = {
        "contents": [{"role": "user", "parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode()}},
        ]}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    model = ImageSettings().image_model.strip() or gemini.IMAGE_MODEL
    parts = await gemini.generate(model, body, client, TIMEOUT_S)
    for part in parts:
        blob = part.get("inlineData") or part.get("inline_data")
        if blob and blob.get("data"):
            return RemontVariant(mime=blob.get("mimeType") or blob.get("mime_type") or "image/png", data_base64=blob["data"])
    raise AiError(502, errors.UPSTREAM, "gemini returned no image")


async def _gemini_edit(image: bytes, mime: str, prompt: str, n: int, client: httpx.AsyncClient) -> list[RemontVariant]:
    # Gemini returns one image per call, so variants are separate requests.
    return list(await asyncio.gather(*(_gemini_one(image, mime, prompt, client) for _ in range(n))))


# Workers AI FLUX.2 models edit a reference photo (multipart input_image_0); tried in order.
# Older SD img2img models were removed from Workers AI (403 code 5018 / 410 Gone).
CF_MODELS = (
    "@cf/black-forest-labs/flux-2-klein-4b",
    "@cf/black-forest-labs/flux-2-klein-9b",
    "@cf/black-forest-labs/flux-2-dev",
)
CF_MAX_SIDE = 1024
CF_SKIP_MARKERS = ("5018", "status 404", "status 410")


def _cf_input(image: bytes) -> tuple[bytes, int, int]:
    """JPEG resized to <=1024 px with sides divisible by 16 (FLUX requirement), plus its size."""
    import cv2  # opencv is already a dependency (Smart Scan)
    import numpy as np

    img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise AiError(422, errors.BAD_IMAGE, "cannot decode image")
    h, w = img.shape[:2]
    scale = min(1.0, CF_MAX_SIDE / max(h, w))
    w, h = max(256, int(w * scale) // 16 * 16), max(256, int(h * scale) // 16 * 16)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), w, h


async def _cloudflare_call(model: str, photo: tuple[bytes, int, int], prompt: str, client: httpx.AsyncClient) -> RemontVariant:
    s = get_settings()
    jpeg, w, h = photo
    res = await client.post(
        f"https://api.cloudflare.com/client/v4/accounts/{s.cloudflare_account_id.strip()}/ai/run/{model}",
        data={"prompt": prompt, "width": str(w), "height": str(h)},
        files={"input_image_0": ("room.jpg", jpeg, "image/jpeg")},
        headers={"Authorization": f"Bearer {s.cloudflare_api_token.strip()}"},
        timeout=TIMEOUT_S,
    )
    detail = f"cloudflare {model} status {res.status_code}: {res.text[:300]}"
    if res.status_code in (401, 403, 404, 410):
        raise AiError(503, errors.IMAGE_NOT_CONFIGURED, detail)
    if res.status_code == 429 or res.status_code >= 500:
        raise AiError(503, errors.BUSY, detail)
    if res.status_code >= 300:
        raise AiError(502, errors.UPSTREAM, detail)
    try:
        data = res.json()["result"]["image"]
    except (ValueError, KeyError, TypeError) as e:
        raise AiError(502, errors.UPSTREAM, f"cloudflare {model} unexpected response") from e
    return RemontVariant(mime="image/jpeg" if data.startswith("/9j/") else "image/png", data_base64=data)


async def _cloudflare_one(photo: tuple[bytes, int, int], prompt: str, client: httpx.AsyncClient) -> RemontVariant:
    chosen = ImageSettings().image_model.strip()
    models = (chosen,) if chosen else CF_MODELS
    for model in models[:-1]:
        try:
            return await _cloudflare_call(model, photo, prompt, client)
        except AiError as e:
            if not any(m in e.log_detail for m in CF_SKIP_MARKERS):
                raise
            log.info("cloudflare model %s unavailable, trying next", model)
    return await _cloudflare_call(models[-1], photo, prompt, client)


async def _cloudflare_edit(image: bytes, mime: str, prompt: str, n: int, client: httpx.AsyncClient) -> list[RemontVariant]:
    photo = _cf_input(image)
    return [await _cloudflare_one(photo, prompt, client) for _ in range(n)]  # sequential: free tier is rate-limited


Adapter = Callable[[bytes, str, str, int, httpx.AsyncClient], Awaitable[list[RemontVariant]]]
PROVIDERS: dict[str, Adapter] = {"openai": _openai_edit, "gemini": _gemini_edit, "cloudflare": _cloudflare_edit}


def provider_name() -> str:
    chosen = ImageSettings().image_provider.strip().lower()
    s = get_settings()
    return chosen or ("openai" if s.image_api_url else "cloudflare" if s.cloudflare_api_token else "gemini")


def is_configured() -> bool:
    s, name = get_settings(), provider_name()
    if name == "gemini":
        return gemini.is_configured()
    if name == "cloudflare":
        return bool(s.cloudflare_account_id.strip() and s.cloudflare_api_token.strip())
    return bool(s.image_api_url and s.image_api_key) and name in PROVIDERS


async def redesign(
    image: bytes, mime: str, style: RemontStyle, notes: str, variants: int, client: httpx.AsyncClient | None = None
) -> RemontResponse:
    if not is_configured():
        raise AiError(503, errors.IMAGE_NOT_CONFIGURED)
    name = provider_name()
    adapter = PROVIDERS[name]
    prompt = build_prompt(style, notes)
    try:
        if client is not None:
            out = await adapter(image, mime, prompt, variants, client)
        else:
            async with httpx.AsyncClient() as own:
                out = await adapter(image, mime, prompt, variants, own)
    except httpx.TimeoutException as e:
        raise AiError(504, errors.TIMEOUT, "image provider timeout") from e
    except httpx.HTTPError as e:
        raise AiError(502, errors.UPSTREAM, f"image provider connection error: {type(e).__name__}") from e
    return RemontResponse(variants=out[:variants], provider=name, style=style)
