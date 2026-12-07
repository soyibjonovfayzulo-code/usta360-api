"""The Smart Scan pipeline: validate → extract_frames → analyze → reconstruct → detect_planes → build_model → scale.

Every stage reports REAL progress (decoded frames, COLMAP log lines, RANSAC planes) into job.json,
which the app polls. Failures carry a machine-readable code; engine logs stay on the server.
"""

import json
import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from . import colmap, jobs, remote, room, video
from .errors import INTERNAL_ERROR, JobCancelled, PipelineError
from .result import scale_geometry
from .settings import get_scan_settings

log = logging.getLogger("usta360.scan")
T = TypeVar("T")
_WRITE_INTERVAL_S = 0.4  # progress is persisted at most this often per stage (plus every 5 %)


class _Reporter:
    """Throttled progress writer for one stage."""

    def __init__(self, job_id: str, stage: str) -> None:
        self.job_id, self.stage = job_id, stage
        self.last_value, self.last_time = 0.0, 0.0

    def __call__(self, value: float) -> None:
        now = time.monotonic()
        if value < 1.0 and value - self.last_value < 0.05 and now - self.last_time < _WRITE_INTERVAL_S:
            return
        self.last_value, self.last_time = value, now
        jobs.set_stage(self.job_id, self.stage, "running", value)


def _run_stage(job_id: str, key: str, fn: Callable[[Callable[[float], None]], T]) -> T:
    jobs.update_job(job_id, lambda j: {**j, "currentStage": key})
    jobs.set_stage(job_id, key, "running", 0.0)
    start = time.monotonic()
    out = fn(_Reporter(job_id, key))
    jobs.set_stage(job_id, key, "done", 1.0)
    log.info("scan %s stage %s took %.1fs", job_id[:8], key, time.monotonic() - start)
    return out


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def reconstruct(frames_dir: Path, work: Path, progress: Callable[[float], None], cancelled: Callable[[], bool]) -> colmap.Reconstruction:
    """Indirection so tests can replace the COLMAP step with a synthetic reconstruction."""
    s = get_scan_settings()
    if s.scan_remote_url and s.scan_remote_key:
        return remote.reconstruct(frames_dir, s.scan_remote_url, s.scan_remote_key, max_features=s.colmap_max_features,
                                  timeout_s=s.colmap_timeout_s, progress=progress, cancelled=cancelled)
    return colmap.reconstruct(
        colmap.find_colmap(s.colmap_path), frames_dir, work,
        use_gpu=s.colmap_use_gpu, dense=s.colmap_dense, timeout_s=s.colmap_timeout_s,
        threads=s.colmap_threads, max_features=s.colmap_max_features, progress=progress, cancelled=cancelled,
    )


def write_result(job_id: str, geometry: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Scales the stored geometry with `reference` and writes result.json + points.json."""
    d = jobs.job_dir(job_id)
    result, points = scale_geometry(geometry, reference, str(reference.get("method", "known_length")))
    _write_json(d / "result.json", {"jobId": job_id, **result})
    _write_json(d / "points.json", {"jobId": job_id, "points": points})
    return result


def _process(job_id: str, cancelled: Callable[[], bool]) -> None:
    s = get_scan_settings()
    d = jobs.job_dir(job_id)
    job = jobs.load_job(job_id)
    src = d / str(job["video"])
    frames_dir, work = d / "frames", d / "colmap"

    def validate(p: Callable[[float], None]) -> video.VideoInfo:
        info = video.probe_video(src, p, cancelled)
        video.validate_info(info, s.scan_min_duration_s, s.scan_max_duration_s, s.scan_min_short_side)
        return info

    info = _run_stage(job_id, "validate", validate)
    jobs.update_job(job_id, lambda j: {**j, "stats": {**j["stats"], "video": info.as_dict()}})
    frames = _run_stage(job_id, "extract_frames", lambda p: video.select_keyframes(
        src, frames_dir, max_frames=s.scan_max_frames, max_side=s.scan_frame_max_side, total_frames=info.frames, progress=p, cancelled=cancelled))
    texture = _run_stage(job_id, "analyze", lambda p: video.analyze_frames(frames_dir, frames, p, cancelled))
    jobs.update_job(job_id, lambda j: {**j, "stats": {**j["stats"], **texture}})
    rec = _run_stage(job_id, "reconstruct", lambda p: reconstruct(frames_dir, work, p, cancelled))
    jobs.update_job(job_id, lambda j: {**j, "stats": {**j["stats"], "registeredImages": rec.registered, "points": int(len(rec.points)), "dense": rec.dense}})
    cloud = room.prepare_cloud(rec.points, rec.colors)
    planes = _run_stage(job_id, "detect_planes", lambda p: room.detect_planes(cloud, progress=p))
    geometry = _run_stage(job_id, "build_model", lambda p: room.build_room(cloud, planes, rec.camera_centers, rec.camera_down))
    _write_json(d / "geometry.json", geometry)
    _run_stage(job_id, "scale", lambda p: write_result(job_id, geometry, job["reference"]))


def _remove_work_files(job_id: str) -> None:
    """Privacy: the video and everything derived from its pixels is removed once processing ends."""
    try:
        d = jobs.job_dir(job_id)
    except jobs.JobNotFound:
        return
    if not (d / "job.json").exists():
        shutil.rmtree(d, ignore_errors=True)  # the job was deleted while running
        return
    for name in ("frames", "colmap"):
        shutil.rmtree(d / name, ignore_errors=True)
    for f in d.glob("video.*"):
        f.unlink(missing_ok=True)


def _fail(job_id: str, code: str, detail: str) -> None:
    def apply(j: jobs.Job) -> jobs.Job:
        stage = j.get("currentStage")
        stages = [{**st, "status": "failed"} if st["key"] == stage and st["status"] == "running" else st for st in j["stages"]]
        return {**j, "state": "failed", "stages": stages, "error": {"code": code, "stage": stage}, "errorDetail": detail[:2000], "finishedAt": jobs.now_ms()}

    jobs.update_job(job_id, apply)


def run_job(job_id: str) -> None:
    """Worker entry point. Never raises: every outcome is recorded in job.json."""
    cancelled = jobs.cancel_event(job_id).is_set
    try:
        jobs.update_job(job_id, lambda j: {**j, "state": "processing", "startedAt": jobs.now_ms()})
        _process(job_id, cancelled)
        jobs.update_job(job_id, lambda j: {**j, "state": "done", "currentStage": None, "finishedAt": jobs.now_ms()})
    except jobs.JobNotFound:
        pass  # deleted by the user while running
    except JobCancelled:
        _safe(lambda: jobs.update_job(job_id, lambda j: {**j, "state": "cancelled", "finishedAt": jobs.now_ms()}))
    except PipelineError as e:
        _safe(lambda: _fail(job_id, e.code, e.detail))
    except Exception as e:  # unexpected bug: keep the details in the server log only
        log.exception("scan job %s crashed", job_id)
        _safe(lambda: _fail(job_id, INTERNAL_ERROR, type(e).__name__))
    finally:
        _remove_work_files(job_id)
        jobs.forget_cancel(job_id)


def _safe(fn: Callable[[], object]) -> None:
    try:
        fn()
    except jobs.JobNotFound:
        pass


def rescale(job_id: str, reference: dict[str, Any]) -> dict[str, Any]:
    """Re-applies a new known measurement without re-running the reconstruction."""
    d = jobs.job_dir(job_id)
    path = d / "geometry.json"
    if not path.exists():
        raise FileNotFoundError("geometry")
    geometry = json.loads(path.read_text(encoding="utf-8"))
    result = write_result(job_id, geometry, reference)

    def apply(j: jobs.Job) -> jobs.Job:
        stages = [{**st, "status": "done", "progress": 1.0} if st["key"] == "scale" else st for st in j["stages"]]
        return {**j, "state": "done", "reference": reference, "stages": stages, "error": None, "errorDetail": None}

    jobs.update_job(job_id, apply)
    return result

