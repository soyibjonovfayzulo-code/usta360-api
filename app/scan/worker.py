"""Background execution of scan jobs. One job at a time: COLMAP already uses every CPU core / the GPU."""

import logging
import os
import threading
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor

from . import pipeline

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan")
_active: set[str] = set()
_lock = threading.Lock()
_log = logging.getLogger("usta360.scan")
PING_EVERY_S = 240  # free hosts (Render) stop the instance after ~15 min without inbound requests


def _keep_awake(done: threading.Event) -> None:
    """Pings our own public URL while a job runs so the host does not put the instance to sleep mid-scan."""
    base = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
    while base and not done.wait(PING_EVERY_S):
        try:
            urllib.request.urlopen(f"{base}/api/health", timeout=30).close()
        except OSError as e:
            _log.warning("keep-awake ping failed: %s", e)


def submit(job_id: str) -> Future[None]:
    with _lock:
        _active.add(job_id)

    def run() -> None:
        done = threading.Event()
        threading.Thread(target=_keep_awake, args=(done,), daemon=True).start()
        try:
            pipeline.run_job(job_id)
        finally:
            done.set()
            with _lock:
                _active.discard(job_id)

    return _executor.submit(run)


def is_active(job_id: str) -> bool:
    """True while the job is queued or running in THIS server process."""
    with _lock:
        return job_id in _active
