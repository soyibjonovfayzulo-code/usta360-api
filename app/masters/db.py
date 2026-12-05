"""SQLite storage for accounts and the masters center (server-side file, parameterized queries only)."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ..storage import area_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    name TEXT NOT NULL,
    phone TEXT,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS masters (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    profession TEXT NOT NULL,
    experience_years INTEGER NOT NULL,
    region TEXT NOT NULL,
    city TEXT NOT NULL,
    service_area TEXT NOT NULL,
    bio TEXT NOT NULL,
    phone TEXT,
    telegram TEXT,
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_masters_profession ON masters(profession);
CREATE INDEX IF NOT EXISTS idx_masters_region ON masters(region);
CREATE TABLE IF NOT EXISTS photos (
    id TEXT PRIMARY KEY,
    master_id TEXT NOT NULL REFERENCES masters(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    master_id TEXT NOT NULL REFERENCES masters(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    author_name TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    text TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE (master_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_reviews_master ON reviews(master_id);
CREATE INDEX IF NOT EXISTS idx_photos_master ON photos(master_id);
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    master_id TEXT NOT NULL REFERENCES masters(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE (master_id, user_id)
);
"""

_override: Path | None = None
_initialized: set[Path] = set()


def set_data_dir(path: Path | None) -> None:
    """Tests point the database + photos at a temporary directory."""
    global _override
    _override = path
    _initialized.clear()


def data_dir() -> Path:
    path = _override if _override is not None else area_dir("masters")
    path.mkdir(parents=True, exist_ok=True)
    return path


def photos_dir() -> Path:
    path = data_dir() / "photos"
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """One short-lived connection per operation; commits on success, rolls back on error."""
    path = data_dir() / "masters.db"
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        if path not in _initialized:
            conn.executescript(SCHEMA)
            _initialized.add(path)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
