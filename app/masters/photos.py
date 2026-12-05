"""Portfolio photo validation and storage: type sniffed from magic bytes, size limit, server-chosen names."""

from pathlib import Path

from fastapi import HTTPException, UploadFile

from .db import photos_dir

MAX_PHOTO_BYTES = 5 * 1024 * 1024
MAX_PHOTOS_PER_MASTER = 12
_CHUNK = 64 * 1024


def sniff_image(head: bytes) -> tuple[str, str] | None:
    """Returns (content_type, extension) for JPEG/PNG/WebP, judged by content (never the client's filename)."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "jpg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "png"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp", "webp"
    return None


async def read_limited(upload: UploadFile, limit: int = MAX_PHOTO_BYTES) -> bytes:
    """Reads the upload in chunks and stops as soon as it exceeds the limit (413)."""
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = await upload.read(_CHUNK)
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, detail="photo_too_large")
        chunks.append(chunk)
    if size == 0:
        raise HTTPException(422, detail="empty_file")
    return b"".join(chunks)


def store_photo(photo_id: str, data: bytes) -> tuple[str, str]:
    """Validates the image and writes it as <photo_id>.<ext>. Returns (filename, content_type)."""
    kind = sniff_image(data[:16])
    if kind is None:
        raise HTTPException(415, detail="unsupported_image_type")
    content_type, ext = kind
    filename = f"{photo_id}.{ext}"
    (photos_dir() / filename).write_bytes(data)
    return filename, content_type


def photo_path(filename: str) -> Path:
    """Resolves a stored file name; refuses anything that would escape the photos directory."""
    root = photos_dir().resolve()
    path = (root / filename).resolve()
    if path.parent != root:
        raise HTTPException(404, detail="photo_not_found")
    return path


def remove_files(filenames: list[str]) -> None:
    for name in filenames:
        try:
            photo_path(name).unlink(missing_ok=True)
        except (OSError, HTTPException):
            continue  # best effort: the DB row is already gone; an orphan file is harmless
