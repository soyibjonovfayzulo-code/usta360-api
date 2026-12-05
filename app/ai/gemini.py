"""Google Gemini REST client (free tier works with a key from aistudio.google.com). No SDK: plain httpx."""

import httpx

from ..config import get_settings
from . import errors
from .errors import AiError

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
TEXT_MODEL = "gemini-flash-latest"  # alias follows the current Flash model
IMAGE_MODEL = "gemini-2.5-flash-image"


def is_configured() -> bool:
    return bool(get_settings().gemini_api_key.strip())


def text_model() -> str:
    return get_settings().gemini_model.strip() or TEXT_MODEL


async def generate(model: str, body: dict, client: httpx.AsyncClient, timeout: float) -> list[dict]:
    """POST :generateContent and return the first candidate's parts; maps HTTP errors to AiError."""
    try:
        res = await client.post(
            f"{API_ROOT}/{model}:generateContent",
            json=body,
            headers={"x-goog-api-key": get_settings().gemini_api_key.strip()},
            timeout=timeout,
        )
    except httpx.TimeoutException as e:
        raise AiError(504, errors.TIMEOUT, "gemini timeout") from e
    except httpx.HTTPError as e:
        raise AiError(502, errors.UPSTREAM, f"gemini connection error: {type(e).__name__}") from e
    if res.status_code in (401, 403, 404):
        raise AiError(503, errors.NOT_CONFIGURED, f"gemini status {res.status_code}")
    if res.status_code == 429 or res.status_code >= 500:
        raise AiError(503, errors.BUSY, f"gemini status {res.status_code}")
    if res.status_code == 400:
        raise AiError(422, errors.REFUSED, "gemini rejected the request (400)")
    if res.status_code >= 300:
        raise AiError(502, errors.UPSTREAM, f"gemini status {res.status_code}")
    try:
        cand = res.json()["candidates"][0]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise AiError(422, errors.REFUSED, "gemini returned no candidates (blocked?)") from e
    reason = cand.get("finishReason", "")
    if reason in ("SAFETY", "PROHIBITED_CONTENT", "IMAGE_SAFETY", "RECITATION"):
        raise AiError(422, errors.REFUSED, f"gemini finish {reason}")
    if reason == "MAX_TOKENS":
        raise AiError(502, errors.INVALID_OUTPUT, "gemini max tokens")
    return cand.get("content", {}).get("parts", [])
