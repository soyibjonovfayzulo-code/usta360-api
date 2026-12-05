"""Background execution of scan jobs. One job at a time: COLMAP already uses every CPU core / the GPU."""

import threading
from concurrent.futures import Future, ThreadPoolExecutor

from . import pipeline

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan")
_active: set[str] = set()
_lock = threading.Lock()


def submit(job_id: str) -> Future[None]:
    with _lock:
        _active.add(job_id)

    def run() -> None:
        try:
            pipeline.run_job(job_id)
        finally:
            with _lock:
                _active.discard(job_id)

    return _executor.submit(run)


def is_active(job_id: str) -> bool:
    """True while the job is queued or running in THIS server process."""
    with _lock:
        return job_id in _active
