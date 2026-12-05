"""Resumable chunked upload into a job directory. Chunks must arrive in order (offset == bytes received),
so a client that lost its connection asks the job for `received` and continues from there."""

from typing import BinaryIO

from . import jobs
from .errors import UNSUPPORTED_CONTAINER

PART_NAME = "upload.part"
_COPY_BLOCK = 1024 * 1024


class UploadRejected(Exception):
    """A chunk that cannot be accepted. `status` is the HTTP status the router returns."""

    def __init__(self, status: int, code: str, message: str, received: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.received = received


def sniff_container(head: bytes) -> str | None:
    """Container family from the first bytes (the extension alone is never trusted)."""
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "iso"  # mp4 / mov / m4v / 3gp
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"  # webm / mkv
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    if len(head) >= 8 and head[4:8] in (b"moov", b"mdat", b"wide", b"free", b"skip"):
        return "iso"  # old QuickTime files without an ftyp atom
    return None


def _copy_limited(src: BinaryIO, dst: BinaryIO, limit: int) -> int:
    """Copies at most `limit` bytes; returns the count, or limit + 1 if the source had more."""
    written = 0
    while True:
        block = src.read(min(_COPY_BLOCK, limit + 1 - written))
        if not block:
            return written
        if written + len(block) > limit:
            return limit + 1
        dst.write(block)
        written += len(block)


def append_chunk(job_id: str, offset: int, src: BinaryIO, chunk_limit: int) -> jobs.Job:
    """Appends one chunk; returns the updated job (state 'queued' once the last byte arrived and the
    container was recognised). Raises UploadRejected or jobs.JobNotFound."""
    with jobs.lock():
        job = jobs.load_job(job_id)
        if job["state"] != "uploading":
            raise UploadRejected(409, "UPLOAD_CLOSED", "upload already finished or job stopped")
        received = int(job["received"])
        if offset != received:
            raise UploadRejected(409, "OFFSET_MISMATCH", "chunk offset does not match received bytes", received)
        part = jobs.job_dir(job_id) / PART_NAME
        with part.open("ab") as dst:
            dst.truncate(received)  # drop bytes of an earlier chunk that failed half-way
            room = min(chunk_limit, int(job["size"]) - received)
            written = _copy_limited(src, dst, room)
            if written > room:
                dst.truncate(received)
                raise UploadRejected(413, "CHUNK_TOO_LARGE", "chunk exceeds the chunk size or the declared file size", received)
        if written == 0:
            raise UploadRejected(400, "EMPTY_CHUNK", "chunk is empty", received)
        job = jobs.update_job(job_id, lambda j: {**j, "received": received + written})
        if job["received"] < job["size"]:
            return job
        return _finalize(job)


def _finalize(job: jobs.Job) -> jobs.Job:
    d = jobs.job_dir(job["id"])
    part = d / PART_NAME
    with part.open("rb") as f:
        head = f.read(16)
    if sniff_container(head) is None:
        part.unlink(missing_ok=True)
        jobs.update_job(job["id"], lambda j: {**j, "state": "failed", "error": {"code": UNSUPPORTED_CONTAINER, "stage": "validate"}})
        raise UploadRejected(415, UNSUPPORTED_CONTAINER, "file is not a supported video container")
    part.replace(d / f"video{job['ext']}")
    return jobs.update_job(job["id"], lambda j: {**j, "state": "queued", "video": f"video{j['ext']}"})
