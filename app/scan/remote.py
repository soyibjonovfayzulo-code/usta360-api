"""COLMAP step on a remote worker (modal_scan.py): post the keyframes, poll, read back the sparse model.

Used when SCAN_REMOTE_URL + SCAN_REMOTE_KEY are set; the free Render instance (0.1 CPU) then only does the light stages.
"""

import io
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np

from .colmap import Reconstruction
from .errors import RECONSTRUCTION_FAILED, RECONSTRUCTION_TIMEOUT, PipelineError

POLL_S = 4.0
REQUEST_TIMEOUT_S = 120.0
# shown while the remote worker runs (it reports no finer progress)
STARTED, RUNNING_MAX = 0.1, 0.9


def _zip_frames(frames_dir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # jpgs are already compressed
        for f in sorted(frames_dir.glob("*.jpg")):
            z.write(f, f.name)
    return buf.getvalue()


def _parse(data: bytes) -> Reconstruction:
    with np.load(io.BytesIO(data)) as z:
        colors = z["colors"] if len(z["colors"]) == len(z["points"]) else None
        return Reconstruction(points=z["points"], camera_centers=z["camera_centers"], camera_down=z["camera_down"],
                              registered=int(z["registered"]), dense=False, colors=colors)


def reconstruct(frames_dir: Path, url: str, key: str, *, max_features: int, timeout_s: int,
                progress: Callable[[float], None], cancelled: Callable[[], bool],
                client: httpx.Client | None = None, sleep: Callable[[float], None] = time.sleep) -> Reconstruction:
    own = client is None
    http = client or httpx.Client(timeout=REQUEST_TIMEOUT_S)
    headers = {"X-Scan-Key": key.strip()}  # pasted keys often carry a trailing space / newline
    base = url.rstrip("/")
    try:
        r = http.post(f"{base}/jobs", params={"max_features": max_features}, content=_zip_frames(frames_dir),
                      headers={**headers, "Content-Type": "application/zip"})
        if r.status_code != 200:
            raise PipelineError(RECONSTRUCTION_FAILED, f"remote worker refused the job ({r.status_code})")
        call_id = r.json()["id"]
        progress(STARTED)
        deadline = time.monotonic() + timeout_s
        started = time.monotonic()
        while True:
            if cancelled():
                raise PipelineError(RECONSTRUCTION_FAILED, "cancelled")
            if time.monotonic() > deadline:
                raise PipelineError(RECONSTRUCTION_TIMEOUT, "remote worker took too long")
            sleep(POLL_S)
            r = http.get(f"{base}/jobs/{call_id}", headers=headers)
            if r.headers.get("content-type", "").startswith("application/octet-stream"):
                return _parse(r.content)
            body = r.json() if r.content else {}
            if body.get("done"):
                raise PipelineError(str(body.get("error") or RECONSTRUCTION_FAILED), "remote COLMAP failed")
            if r.status_code >= 500:
                continue  # transient worker hiccup: keep polling until the deadline
            # ease towards RUNNING_MAX: ~half way after 2 minutes
            elapsed = time.monotonic() - started
            progress(STARTED + (RUNNING_MAX - STARTED) * elapsed / (elapsed + 120))
    except httpx.HTTPError as e:
        raise PipelineError(RECONSTRUCTION_FAILED, f"remote worker unreachable: {type(e).__name__}") from e
    finally:
        if own:
            http.close()
