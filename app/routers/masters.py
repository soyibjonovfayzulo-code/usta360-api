"""Masters center: real registered specialists only (no seeded data), portfolio photos, reviews, abuse reports."""

from typing import Any, Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from ..masters import repository as repo
from ..masters.db import connect
from ..masters.photos import MAX_PHOTOS_PER_MASTER, photo_path, read_limited, remove_files, store_photo
from ..masters.schemas import KINDS, PROFESSIONS, REGIONS, MasterIn, ReportIn, ReviewIn
from ..masters.security import current_user_id, optional_user_id

router = APIRouter()

MAX_PAGE_SIZE = 50


def _check_choice(value: str | None, allowed: tuple[str, ...], code: str) -> str | None:
    if value is None or value == "":
        return None
    if value not in allowed:
        raise HTTPException(422, detail=code)
    return value


def _own_master_id(db: Any, uid: str) -> str:
    master_id = repo.find_master_id_for_user(db, uid)
    if not master_id:
        raise HTTPException(404, detail="master_profile_missing")
    return master_id


@router.get("/status")
def status() -> dict[str, object]:
    from ..masters.security import auth_configured

    return {"configured": auth_configured()}


@router.get("")
def list_masters(
    profession: str | None = None,
    region: str | None = None,
    kind: str | None = None,
    city: str | None = Query(default=None, max_length=80),
    min_rating: float | None = Query(default=None, ge=1, le=5),
    q: str | None = Query(default=None, max_length=100),
    sort: Literal["rating", "experience", "recent"] = "rating",
    page: int = Query(default=1, ge=1, le=10_000),
    limit: int = Query(default=20, ge=1, le=MAX_PAGE_SIZE),
) -> dict[str, Any]:
    with connect() as db:
        return repo.list_masters(
            db,
            profession=_check_choice(profession, PROFESSIONS, "invalid_profession"),
            region=_check_choice(region, REGIONS, "invalid_region"),
            kind=_check_choice(kind, KINDS, "invalid_kind"),
            city=city or None,
            min_rating=min_rating,
            query=q or None,
            sort=sort,
            page=page,
            limit=limit,
        )


@router.get("/me")
def get_own(uid: str = Depends(current_user_id)) -> dict[str, Any]:
    with connect() as db:
        row = repo.get_master_row(db, _own_master_id(db, uid), include_hidden=True)
        assert row is not None
        return repo.master_detail(db, row, uid)


@router.put("/me")
def upsert_own(body: MasterIn, uid: str = Depends(current_user_id)) -> dict[str, Any]:
    with connect() as db:
        if not repo.find_user(db, uid):
            raise HTTPException(401, detail="invalid_token")
        master_id = repo.upsert_master(db, uid, body)
        row = repo.get_master_row(db, master_id, include_hidden=True)
        assert row is not None
        return repo.master_detail(db, row, uid)


@router.delete("/me", status_code=204)
def delete_own(uid: str = Depends(current_user_id)) -> None:
    with connect() as db:
        files = repo.delete_master(db, _own_master_id(db, uid))
    remove_files(files)


@router.post("/me/photos", status_code=201)
async def upload_photo(file: UploadFile = File(...), uid: str = Depends(current_user_id)) -> dict[str, Any]:
    with connect() as db:
        master_id = _own_master_id(db, uid)
        if repo.count_photos(db, master_id) >= MAX_PHOTOS_PER_MASTER:
            raise HTTPException(409, detail="photo_limit_reached")
    data = await read_limited(file)
    photo_id = repo.new_id()
    filename, content_type = store_photo(photo_id, data)
    try:
        with connect() as db:
            repo.insert_photo(db, photo_id, master_id, filename, content_type)
    except Exception:
        remove_files([filename])
        raise
    return {"id": photo_id, "content_type": content_type}


@router.delete("/me/photos/{photo_id}", status_code=204)
def delete_photo(photo_id: str, uid: str = Depends(current_user_id)) -> None:
    with connect() as db:
        master_id = _own_master_id(db, uid)
        photo = repo.find_photo(db, photo_id)
        if not photo or photo["master_id"] != master_id:
            raise HTTPException(404, detail="photo_not_found")
        repo.delete_photo(db, photo_id)
    remove_files([photo["filename"]])


@router.get("/photos/{photo_id}")
def get_photo(photo_id: str) -> FileResponse:
    with connect() as db:
        photo = repo.find_photo(db, photo_id)
    if not photo or photo["hidden"]:
        raise HTTPException(404, detail="photo_not_found")
    path = photo_path(photo["filename"])
    if not path.is_file():
        raise HTTPException(404, detail="photo_not_found")
    return FileResponse(path, media_type=photo["content_type"], headers={"Cache-Control": "public, max-age=86400"})


@router.get("/{master_id}")
def get_master(master_id: str, viewer: str | None = Depends(optional_user_id)) -> dict[str, Any]:
    with connect() as db:
        row = repo.get_master_row(db, master_id)
        if not row:
            raise HTTPException(404, detail="master_not_found")
        return repo.master_detail(db, row, viewer)


@router.post("/{master_id}/reviews", status_code=201)
def add_review(master_id: str, body: ReviewIn, uid: str = Depends(current_user_id)) -> dict[str, Any]:
    with connect() as db:
        row = repo.get_master_row(db, master_id)
        if not row:
            raise HTTPException(404, detail="master_not_found")
        if row["user_id"] == uid:
            raise HTTPException(403, detail="cannot_review_self")
        user = repo.find_user(db, uid)
        if not user:
            raise HTTPException(401, detail="invalid_token")
        if repo.has_review(db, master_id, uid):
            raise HTTPException(409, detail="already_reviewed")
        repo.insert_review(db, master_id, uid, user["name"], body.rating, body.text)
        updated = repo.get_master_row(db, master_id)
        assert updated is not None
        return repo.master_detail(db, updated, uid)


@router.post("/{master_id}/report", status_code=201)
def report_master(master_id: str, body: ReportIn, uid: str = Depends(current_user_id)) -> dict[str, Any]:
    with connect() as db:
        row = repo.get_master_row(db, master_id)
        if not row:
            raise HTTPException(404, detail="master_not_found")
        if row["user_id"] == uid:
            raise HTTPException(403, detail="cannot_report_self")
        if repo.has_report(db, master_id, uid):
            raise HTTPException(409, detail="already_reported")
        hidden = repo.insert_report(db, master_id, uid, body.reason.strip())
    return {"ok": True, "hidden": hidden}
