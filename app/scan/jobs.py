"""Scan job store: one directory per job under <storage>/scan/<job_id>/ with an atomically written job.json.

Layout of a job directory (no user-provided names ever reach the filesystem):
  job.json        state (see new_job)
  upload.part     bytes received so far (while uploading)
  video<ext>      the complete upload
  frames/         extracted keyframes (JPEG)
  colmap/         reconstruction workspace
  geometry.json   unscaled room analysis (lets the user re-scale without re-running)
  result.json     scaled room result
  points.json     downsampled, scaled point cloud for preview
The video, frames and reconstruction workspace are deleted as soon as processing ends.
"""

import json
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..storage import safe_child
from .settings import get_scan_settings

TERMINAL_STATES = ("done", "failed", "cancelled")
INTERNAL_FIELDS = ("ext", "video", "errorDetail")
STAGES = ("validate", "extract_frames", "analyze", "reconstruct", "detect_planes", "build_model", "scale")
ALLOWED_EXTENSIONS = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".3gp", ".avi")
ACTIVE_STATES = ("uploading", "queued", "processing")

_lock = threading.RLock()
_cancel_events: dict[str, threading.Event] = {}
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")

Job = dict[str, Any]


class JobNotFound(Exception):
    pass


def lock() -> "threading.RLock":
    """The store lock (re-entrant): hold it for read-check-write sequences spanning several calls."""
    return _lock


def now_ms() -> int:
    return int(time.time() * 1000)


def display_name(raw: str) -> str:
    """Name shown back to the user only (never used as a path): last path part, no control chars."""
    name = _CONTROL.sub("", raw.replace("\\", "/").split("/")[-1]).strip()
    return name[:120] or "video"


def extension_of(file_name: str) -> str | None:
    ext = Path(display_name(file_name)).suffix.lower()
    return ext if ext in ALLOWED_EXTENSIONS else None


def job_dir(job_id: str) -> Path:
    try:
        return safe_child("scan", job_id)
    except ValueError as e:
        raise JobNotFound(job_id) from e


def new_job(file_name: str, size: int, mime_type: str, ext: str, reference: dict[str, Any]) -> Job:
    job_id = secrets.token_hex(16)
    t = now_ms()
    job: Job = {
        "id": job_id,
        "state": "uploading",
        "fileName": display_name(file_name),
        "ext": ext,
        "mimeType": mime_type[:100],
        "size": size,
        "received": 0,
        "reference": reference,
        "stages": [{"key": k, "status": "pending", "progress": 0.0} for k in STAGES],
        "error": None,
        "video": None,
        "stats": {},
        "createdAt": t,
        "updatedAt": t,
    }
    d = job_dir(job_id)
    d.mkdir(parents=True, exist_ok=False)
    save_job(job)
    return job


def save_job(job: Job) -> None:
    d = job_dir(job["id"])
    tmp = d / "job.json.tmp"
    tmp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, d / "job.json")


def load_job(job_id: str) -> Job:
    path = job_dir(job_id) / "job.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise JobNotFound(job_id) from e


def update_job(job_id: str, fn: Callable[[Job], Job]) -> Job:
    """Read-modify-write under the store lock. `fn` returns a NEW job dict."""
    with _lock:
        job = fn(load_job(job_id))
        job = {**job, "updatedAt": now_ms()}
        save_job(job)
        return job


def set_stage(job_id: str, key: str, status: str, progress: float | None = None) -> Job:
    def apply(job: Job) -> Job:
        stages = [
            {**s, "status": status, "progress": s["progress"] if progress is None else round(max(0.0, min(1.0, progress)), 4)}
            if s["key"] == key
            else s
            for s in job["stages"]
        ]
        return {**job, "stages": stages}

    return update_job(job_id, apply)


def cancel_event(job_id: str) -> threading.Event:
    with _lock:
        return _cancel_events.setdefault(job_id, threading.Event())


def request_cancel(job_id: str) -> None:
    cancel_event(job_id).set()


def forget_cancel(job_id: str) -> None:
    with _lock:
        _cancel_events.pop(job_id, None)


def delete_job(job_id: str) -> None:
    d = job_dir(job_id)
    request_cancel(job_id)
    if not (d / "job.json").exists():
        raise JobNotFound(job_id)
    with _lock:
        shutil.rmtree(d, ignore_errors=True)


def cleanup_expired(scan_root: Path) -> int:
    """Removes jobs not updated within the retention period (privacy promise shown in the consent dialog)."""
    limit = now_ms() - get_scan_settings().scan_retention_hours * 3600 * 1000
    removed = 0
    for d in scan_root.iterdir() if scan_root.exists() else []:
        try:
            job = json.loads((d / "job.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("updatedAt", 0) < limit and job.get("state") != "processing":
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
    return removed


def public_view(job: Job) -> Job:
    """What the API returns for a job (no internal fields, no server paths or engine logs)."""
    return {k: v for k, v in job.items() if k not in INTERNAL_FIELDS}
