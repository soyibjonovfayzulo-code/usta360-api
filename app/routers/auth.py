"""Accounts for the masters center: email + password (scrypt), HMAC-signed session tokens, login rate limit."""

import sqlite3
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from ..masters import repository as repo
from ..masters.db import connect
from ..masters.ratelimit import login_limiter
from ..masters.schemas import LoginIn, RegisterIn
from ..masters.security import TOKEN_TTL_SECONDS, auth_configured, create_token, current_user_id, hash_password, verify_password

router = APIRouter()

# A real hash of a random string: lets unknown e-mails cost the same scrypt time as wrong passwords.
_DUMMY_HASH = hash_password("usta360-timing-equalizer")


def _require_configured() -> None:
    if not auth_configured():
        raise HTTPException(503, detail="auth_not_configured")


def _session(user: sqlite3.Row, master_id: str | None) -> dict[str, Any]:
    issued = int(time.time())
    return {
        "token": create_token(user["id"], now=issued),
        "expires_at": (issued + TOKEN_TTL_SECONDS) * 1000,
        "user": repo.public_user(user, master_id),
    }


def _client_key(request: Request, email: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{host}|{email}"


@router.get("/status")
def status() -> dict[str, object]:
    return {"configured": auth_configured()}


@router.post("/register", status_code=201)
def register(body: RegisterIn) -> dict[str, Any]:
    _require_configured()
    password_hash = hash_password(body.password)
    with connect() as db:
        if repo.find_user_by_email(db, body.email):
            raise HTTPException(409, detail="email_exists")
        try:
            uid = repo.insert_user(db, body.email, password_hash, body.name, body.phone)
        except sqlite3.IntegrityError as exc:  # concurrent registration with the same e-mail
            raise HTTPException(409, detail="email_exists") from exc
        user = repo.find_user(db, uid)
    assert user is not None
    return _session(user, None)


@router.post("/login", response_model=None)
def login(body: LoginIn, request: Request) -> dict[str, Any] | JSONResponse:
    _require_configured()
    key = _client_key(request, body.email)
    wait = login_limiter.retry_after(key)
    if wait:
        return JSONResponse({"detail": "too_many_attempts", "retry_after": wait}, status_code=429, headers={"Retry-After": str(wait)})
    with connect() as db:
        user = repo.find_user_by_email(db, body.email)
        master_id = repo.find_master_id_for_user(db, user["id"]) if user else None
    ok = verify_password(body.password, user["password_hash"] if user else _DUMMY_HASH)
    if not user or not ok:
        login_limiter.record_failure(key)
        raise HTTPException(401, detail="invalid_credentials")
    login_limiter.reset(key)
    return _session(user, master_id)


@router.get("/me")
def me(uid: str = Depends(current_user_id)) -> dict[str, Any]:
    with connect() as db:
        user = repo.find_user(db, uid)
        if not user:
            raise HTTPException(401, detail="invalid_token")
        return repo.public_user(user, repo.find_master_id_for_user(db, uid))
