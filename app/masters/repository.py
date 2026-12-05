"""SQL for users, master profiles, photos, reviews and reports. Parameterized queries only."""

import sqlite3
import time
import uuid
from typing import Any

from .schemas import MasterIn

REVIEWS_IN_DETAIL = 50
# Reports from this many distinct users hide a profile until an operator reviews it (see docs/INTEGRATIONS.md).
REPORTS_TO_HIDE = 3

# Whitelisted ORDER BY fragments: user input only selects a key, never reaches SQL text.
_ORDER_BY = {
    "rating": "COALESCE(r.avg_rating, 0) DESC, COALESCE(r.reviews_count, 0) DESC, m.updated_at DESC",
    "experience": "m.experience_years DESC, m.updated_at DESC",
    "recent": "m.updated_at DESC",
}

_SELECT_MASTER = """
SELECT m.*, r.avg_rating, COALESCE(r.reviews_count, 0) AS reviews_count,
       (SELECT p.id FROM photos p WHERE p.master_id = m.id ORDER BY p.created_at LIMIT 1) AS cover_photo_id
FROM masters m
LEFT JOIN (SELECT master_id, AVG(rating) AS avg_rating, COUNT(*) AS reviews_count FROM reviews GROUP BY master_id) r
  ON r.master_id = m.id
"""


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def new_id() -> str:
    return uuid.uuid4().hex


# --- users -----------------------------------------------------------------------------------------


def find_user_by_email(db: sqlite3.Connection, email: str) -> sqlite3.Row | None:
    return db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()


def find_user(db: sqlite3.Connection, user_id: str) -> sqlite3.Row | None:
    return db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def insert_user(db: sqlite3.Connection, email: str, password_hash: str, name: str, phone: str | None) -> str:
    uid = new_id()
    db.execute(
        "INSERT INTO users (id, email, password_hash, name, phone, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (uid, email, password_hash, name, phone, now_ms()),
    )
    return uid


def public_user(row: sqlite3.Row, master_id: str | None = None) -> dict[str, Any]:
    return {"id": row["id"], "email": row["email"], "name": row["name"], "phone": row["phone"], "master_id": master_id}


# --- masters ---------------------------------------------------------------------------------------


def _summary(row: sqlite3.Row) -> dict[str, Any]:
    avg = row["avg_rating"]
    return {
        "id": row["id"],
        "name": row["name"],
        "kind": row["kind"],
        "profession": row["profession"],
        "experience_years": row["experience_years"],
        "region": row["region"],
        "city": row["city"],
        "service_area": row["service_area"],
        "average_rating": round(avg, 2) if avg is not None else None,
        "reviews_count": row["reviews_count"],
        "cover_photo_id": row["cover_photo_id"],
        "updated_at": row["updated_at"],
    }


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_masters(
    db: sqlite3.Connection,
    *,
    profession: str | None,
    region: str | None,
    kind: str | None,
    city: str | None,
    min_rating: float | None,
    query: str | None,
    sort: str,
    page: int,
    limit: int,
) -> dict[str, Any]:
    clauses = ["m.hidden = 0"]
    args: list[Any] = []
    for column, value in (("m.profession", profession), ("m.region", region), ("m.kind", kind)):
        if value:
            clauses.append(f"{column} = ?")
            args.append(value)
    if city:
        clauses.append("m.city = ? COLLATE NOCASE")
        args.append(city.strip())
    if min_rating is not None:
        clauses.append("r.avg_rating >= ?")
        args.append(min_rating)
    if query:
        like = f"%{_escape_like(query.strip())}%"
        clauses.append("(m.name LIKE ? ESCAPE '\\' OR m.bio LIKE ? ESCAPE '\\' OR m.service_area LIKE ? ESCAPE '\\' OR m.city LIKE ? ESCAPE '\\')")
        args += [like, like, like, like]
    where = " AND ".join(clauses)
    count_sql = (
        "SELECT COUNT(*) AS n FROM masters m LEFT JOIN "
        "(SELECT master_id, AVG(rating) AS avg_rating FROM reviews GROUP BY master_id) r ON r.master_id = m.id "
        f"WHERE {where}"
    )
    total = db.execute(count_sql, args).fetchone()["n"]
    rows = db.execute(
        f"{_SELECT_MASTER} WHERE {where} ORDER BY {_ORDER_BY[sort]} LIMIT ? OFFSET ?",
        [*args, limit, (page - 1) * limit],
    ).fetchall()
    return {"items": [_summary(r) for r in rows], "total": total, "page": page, "limit": limit}


def get_master_row(db: sqlite3.Connection, master_id: str, *, include_hidden: bool = False) -> sqlite3.Row | None:
    sql = f"{_SELECT_MASTER} WHERE m.id = ?" + ("" if include_hidden else " AND m.hidden = 0")
    return db.execute(sql, (master_id,)).fetchone()


def find_master_id_for_user(db: sqlite3.Connection, user_id: str) -> str | None:
    row = db.execute("SELECT id FROM masters WHERE user_id = ?", (user_id,)).fetchone()
    return row["id"] if row else None


def master_detail(db: sqlite3.Connection, row: sqlite3.Row, viewer_id: str | None = None) -> dict[str, Any]:
    data = _summary(row)
    data.update(
        {
            "bio": row["bio"],
            "phone": row["phone"],
            "telegram": row["telegram"],
            "hidden": bool(row["hidden"]),
            "created_at": row["created_at"],
            "is_own": viewer_id is not None and viewer_id == row["user_id"],
        }
    )
    photos = db.execute("SELECT id, created_at FROM photos WHERE master_id = ? ORDER BY created_at", (row["id"],)).fetchall()
    data["photos"] = [dict(p) for p in photos]
    reviews = db.execute(
        "SELECT id, user_id, author_name, rating, text, created_at FROM reviews WHERE master_id = ? ORDER BY created_at DESC LIMIT ?",
        (row["id"], REVIEWS_IN_DETAIL),
    ).fetchall()
    data["reviews"] = [
        {k: rv[k] for k in ("id", "author_name", "rating", "text", "created_at")} | {"is_own": rv["user_id"] == viewer_id} for rv in reviews
    ]
    data["viewer_has_reviewed"] = viewer_id is not None and has_review(db, row["id"], viewer_id)
    return data


def upsert_master(db: sqlite3.Connection, user_id: str, body: MasterIn) -> str:
    now = now_ms()
    existing = find_master_id_for_user(db, user_id)
    values = (
        body.name,
        body.kind,
        body.profession,
        body.experience_years,
        body.region,
        body.city,
        body.service_area,
        body.bio,
        body.phone,
        body.telegram,
    )
    if existing:
        db.execute(
            "UPDATE masters SET name = ?, kind = ?, profession = ?, experience_years = ?, region = ?, city = ?, "
            "service_area = ?, bio = ?, phone = ?, telegram = ?, updated_at = ? WHERE id = ?",
            (*values, now, existing),
        )
        return existing
    master_id = new_id()
    db.execute(
        "INSERT INTO masters (name, kind, profession, experience_years, region, city, service_area, bio, phone, telegram, "
        "id, user_id, hidden, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
        (*values, master_id, user_id, now, now),
    )
    return master_id


def delete_master(db: sqlite3.Connection, master_id: str) -> list[str]:
    """Deletes the profile (photos/reviews/reports cascade). Returns photo file names to remove from disk."""
    files = [r["filename"] for r in db.execute("SELECT filename FROM photos WHERE master_id = ?", (master_id,)).fetchall()]
    db.execute("DELETE FROM masters WHERE id = ?", (master_id,))
    return files


# --- photos ----------------------------------------------------------------------------------------


def count_photos(db: sqlite3.Connection, master_id: str) -> int:
    return db.execute("SELECT COUNT(*) AS n FROM photos WHERE master_id = ?", (master_id,)).fetchone()["n"]


def insert_photo(db: sqlite3.Connection, photo_id: str, master_id: str, filename: str, content_type: str) -> None:
    db.execute(
        "INSERT INTO photos (id, master_id, filename, content_type, created_at) VALUES (?, ?, ?, ?, ?)",
        (photo_id, master_id, filename, content_type, now_ms()),
    )


def find_photo(db: sqlite3.Connection, photo_id: str) -> sqlite3.Row | None:
    return db.execute(
        "SELECT p.*, m.hidden FROM photos p JOIN masters m ON m.id = p.master_id WHERE p.id = ?", (photo_id,)
    ).fetchone()


def delete_photo(db: sqlite3.Connection, photo_id: str) -> None:
    db.execute("DELETE FROM photos WHERE id = ?", (photo_id,))


# --- reviews & reports -----------------------------------------------------------------------------


def has_review(db: sqlite3.Connection, master_id: str, user_id: str) -> bool:
    return db.execute("SELECT 1 FROM reviews WHERE master_id = ? AND user_id = ?", (master_id, user_id)).fetchone() is not None


def insert_review(db: sqlite3.Connection, master_id: str, user_id: str, author_name: str, rating: int, text: str) -> None:
    db.execute(
        "INSERT INTO reviews (id, master_id, user_id, author_name, rating, text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (new_id(), master_id, user_id, author_name, rating, text, now_ms()),
    )


def has_report(db: sqlite3.Connection, master_id: str, user_id: str) -> bool:
    return db.execute("SELECT 1 FROM reports WHERE master_id = ? AND user_id = ?", (master_id, user_id)).fetchone() is not None


def insert_report(db: sqlite3.Connection, master_id: str, user_id: str, reason: str) -> bool:
    """Stores the report; returns True when the profile got hidden by reaching the threshold."""
    db.execute(
        "INSERT INTO reports (id, master_id, user_id, reason, created_at) VALUES (?, ?, ?, ?, ?)",
        (new_id(), master_id, user_id, reason, now_ms()),
    )
    count = db.execute("SELECT COUNT(*) AS n FROM reports WHERE master_id = ?", (master_id,)).fetchone()["n"]
    if count >= REPORTS_TO_HIDE:
        db.execute("UPDATE masters SET hidden = 1 WHERE id = ?", (master_id,))
        return True
    return False
