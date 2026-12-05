"""Password hashing (scrypt) and signed session tokens (HMAC-SHA256 with AUTH_SECRET from backend/.env)."""

import base64
import hashlib
import hmac
import json
import secrets
import time

from fastapi import Header, HTTPException

from ..config import get_settings

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
TOKEN_TTL_SECONDS = 30 * 24 * 3600
MIN_SECRET_LEN = 32


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_hex, digest_hex = stored.split("$")
        if algo != "scrypt":
            return False
        digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=int(n), r=int(r), p=int(p), dklen=32)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)


def auth_configured() -> bool:
    return len(get_settings().auth_secret) >= MIN_SECRET_LEN


def _secret() -> bytes:
    secret = get_settings().auth_secret
    if len(secret) < MIN_SECRET_LEN:
        raise HTTPException(503, detail="auth_not_configured")
    return secret.encode()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_token(user_id: str, ttl: int = TOKEN_TTL_SECONDS, now: float | None = None) -> str:
    issued = int(now if now is not None else time.time())
    payload = _b64(json.dumps({"uid": user_id, "iat": issued, "exp": issued + ttl}, separators=(",", ":")).encode())
    sig = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def verify_token(token: str, now: float | None = None) -> str | None:
    """Returns the user id for a valid, unexpired token; None for tampered/expired/malformed tokens."""
    try:
        payload, sig = token.split(".")
        expected = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected):
            return None
        data = json.loads(_unb64(payload))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("uid"), str) or not isinstance(data.get("exp"), int):
        return None
    if data["exp"] <= int(now if now is not None else time.time()):
        return None
    return data["uid"]


def optional_user_id(authorization: str | None = Header(default=None)) -> str | None:
    """FastAPI dependency for public endpoints that personalise output when a valid token is sent."""
    if not authorization or not authorization.startswith("Bearer ") or not auth_configured():
        return None
    return verify_token(authorization.removeprefix("Bearer ").strip())


def current_user_id(authorization: str | None = Header(default=None)) -> str:
    """FastAPI dependency: requires `Authorization: Bearer <token>`."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, detail="login_required")
    uid = verify_token(authorization.removeprefix("Bearer ").strip())
    if uid is None:
        raise HTTPException(401, detail="invalid_token")
    return uid
