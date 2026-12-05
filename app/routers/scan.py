"""/api/scan — Smart Scan: capabilities, job create, chunked upload, status, cancel, result, re-scale, delete.

Errors use `detail = {"code": <MACHINE_CODE>, "message": <english text>}`; the app translates the code.
Job ids are 128-bit random tokens validated by storage.safe_child (no path traversal possible).
"""

import json
from typing import Any, Literal, NoReturn

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from ..scan import colmap, jobs, pipeline, worker
from ..scan.errors import SCALE_REFERENCE_UNAVAILABLE, SERVER_RESTARTED, PipelineError
from ..scan.settings import get_scan_settings
from ..scan.upload import UploadRejected, append_chunk
from ..storage import area_dir

router = APIRouter()

ALLOWED_MIME_PREFIXES = ("video/",)
NEUTRAL_MIME = ("", "application/octet-stream")


class ScaleReference(BaseModel):
    kind: Literal["ceiling_height", "room_length", "room_width"]
    meters: float = Field(gt=0.3, le=50)
    method: Literal["known_length", "ar"] = "known_length"


class CreateJob(BaseModel):
    fileName: str = Field(min_length=1, max_length=255)
    size: int = Field(gt=0)
    mimeType: str = Field(default="", max_length=100)
    reference: ScaleReference


def _error(status: int, code: str, message: str, **extra: Any) -> NoReturn:
    raise HTTPException(status_code=status, detail={"code": code, "message": message, **extra})


def _load(job_id: str) -> jobs.Job:
    try:
        return jobs.load_job(job_id)
    except jobs.JobNotFound:
        _error(404, "JOB_NOT_FOUND", "scan job not found (deleted or expired)")


def _engine() -> dict[str, Any]:
    s = get_scan_settings()
    exe = colmap.find_colmap(s.colmap_path)
    reason = None if exe else ("path_not_found" if s.colmap_path else "not_configured")
    return {"available": exe is not None, "name": "colmap", "reason": reason, "gpu": s.colmap_use_gpu, "dense": s.colmap_dense}


@router.get("/status")  # uniform probe, like the other routers
@router.get("/capabilities")
def capabilities() -> dict[str, Any]:
    """What this server can do. The app hides upload/record when the engine is not available."""
    s = get_scan_settings()
    return {
        "engine": _engine(),
        "limits": {
            "maxVideoBytes": s.max_video_bytes,
            "chunkBytes": s.chunk_bytes,
            "minDurationS": s.scan_min_duration_s,
            "maxDurationS": s.scan_max_duration_s,
            "minShortSide": s.scan_min_short_side,
            "extensions": list(jobs.ALLOWED_EXTENSIONS),
        },
        "retentionHours": s.scan_retention_hours,
        "stages": list(jobs.STAGES),
        "openingsDetection": True,  # open doorways / windows with something visible behind them
    }


@router.post("/jobs", status_code=201)
def create_job(body: CreateJob) -> jobs.Job:
    s = get_scan_settings()
    jobs.cleanup_expired(area_dir("scan"))
    ext = jobs.extension_of(body.fileName)
    if ext is None:
        _error(415, "UNSUPPORTED_FILE_TYPE", f"allowed: {', '.join(jobs.ALLOWED_EXTENSIONS)}")
    mime = body.mimeType.strip().lower()
    if mime not in NEUTRAL_MIME and not mime.startswith(ALLOWED_MIME_PREFIXES):
        _error(415, "UNSUPPORTED_FILE_TYPE", "only video files are accepted")
    if body.size > s.max_video_bytes:
        _error(413, "VIDEO_TOO_LARGE", f"max {s.scan_max_video_mb} MB", maxBytes=s.max_video_bytes)
    job = jobs.new_job(body.fileName, body.size, mime, ext, body.reference.model_dump())
    return jobs.public_view(job)


@router.post("/jobs/{job_id}/chunks")
def upload_chunk(job_id: str, offset: int = Form(ge=0), chunk: UploadFile = File()) -> jobs.Job:
    """Appends bytes [offset, offset + len). On the last byte the job is queued for processing."""
    _load(job_id)
    try:
        job = append_chunk(job_id, offset, chunk.file, get_scan_settings().chunk_bytes)
    except UploadRejected as e:
        _error(e.status, e.code, e.message, received=e.received)
    except jobs.JobNotFound:
        _error(404, "JOB_NOT_FOUND", "scan job not found (deleted or expired)")
    if job["state"] == "queued":
        worker.submit(job_id)
    return jobs.public_view(job)


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> jobs.Job:
    job = _load(job_id)
    if job["state"] in ("queued", "processing") and not worker.is_active(job_id):
        # the server restarted while this job was running; its work files are gone with the process state
        job = jobs.update_job(job_id, lambda j: {**j, "state": "failed", "error": {"code": SERVER_RESTARTED, "stage": j.get("currentStage")}})
    return jobs.public_view(job)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> jobs.Job:
    job = _load(job_id)
    if job["state"] in jobs.TERMINAL_STATES:
        return jobs.public_view(job)
    jobs.request_cancel(job_id)
    if job["state"] == "uploading" or not worker.is_active(job_id):
        job = jobs.update_job(job_id, lambda j: {**j, "state": "cancelled", "finishedAt": jobs.now_ms()})
    return jobs.public_view(job)


def _read_json(job_id: str, name: str) -> dict[str, Any]:
    job = _load(job_id)
    path = jobs.job_dir(job_id) / name
    if job["state"] != "done" or not path.exists():
        _error(409, "RESULT_NOT_READY", f"job state is {job['state']}")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/jobs/{job_id}/result")
def get_result(job_id: str) -> dict[str, Any]:
    return _read_json(job_id, "result.json")


@router.get("/jobs/{job_id}/points")
def get_points(job_id: str) -> dict[str, Any]:
    return _read_json(job_id, "points.json")


@router.post("/jobs/{job_id}/scale")
def rescale_job(job_id: str, body: ScaleReference) -> dict[str, Any]:
    job = _load(job_id)
    if job["state"] in ("uploading", "queued", "processing"):
        _error(409, "JOB_RUNNING", "wait until processing has finished")
    try:
        return {"jobId": job_id, **pipeline.rescale(job_id, body.model_dump())}
    except FileNotFoundError:
        _error(409, "NO_GEOMETRY", "this scan has no room geometry to scale")
    except PipelineError as e:
        status = 422 if e.code == SCALE_REFERENCE_UNAVAILABLE else 500
        _error(status, e.code, e.detail or e.code)


@router.delete("/jobs/{job_id}", status_code=204)
def delete_job(job_id: str) -> Response:
    """Deletes the uploaded video, intermediate files and results (stops processing first)."""
    _load(job_id)
    try:
        jobs.delete_job(job_id)
    except jobs.JobNotFound:
        _error(404, "JOB_NOT_FOUND", "scan job not found (deleted or expired)")
    return Response(status_code=204)
