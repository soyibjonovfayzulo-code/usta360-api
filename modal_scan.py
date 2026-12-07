"""Smart Scan's heavy step (COLMAP) on Modal: an 8-CPU container starts per scan and stops when it is done.

Render keeps the upload, keyframes and room geometry; it posts the keyframes here, polls, and gets the sparse model
back (app/scan/remote.py). Deploy from backend/:
    modal secret create usta360-scan SCAN_REMOTE_KEY=<random key>   # the same key goes into Render's SCAN_REMOTE_KEY
    modal deploy modal_scan.py
"""

import io
import tempfile
import zipfile
from pathlib import Path

import modal

CPUS = 8
MAX_UPLOAD_BYTES = 300 * 1024 * 1024
TIMEOUT_S = 1800

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("colmap", "libgl1", "libglib2.0-0")
    .pip_install_from_requirements("requirements.txt")
    .env({"QT_QPA_PLATFORM": "offscreen"})
    .add_local_python_source("app")
)
app = modal.App("usta360-scan", image=image)


@app.function(cpu=CPUS, memory=8192, timeout=TIMEOUT_S)
def run_colmap(frames_zip: bytes, max_features: int) -> bytes:
    """Keyframes (zip of *.jpg) → sparse model as .npz (points, camera_centers, camera_down, colors, registered)."""
    import numpy as np

    from app.scan import colmap

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        frames = root / "frames"
        frames.mkdir()
        with zipfile.ZipFile(io.BytesIO(frames_zip)) as z:
            for name in z.namelist():
                if name.endswith(".jpg") and "/" not in name and ".." not in name:  # flat jpg names only
                    (frames / name).write_bytes(z.read(name))
        rec = colmap.reconstruct(
            colmap.find_colmap(""), frames, root / "work", use_gpu=False, dense=False, timeout_s=TIMEOUT_S - 60,
            threads=CPUS, max_features=max_features, progress=lambda _f: None, cancelled=lambda: False,
        )
    out = io.BytesIO()
    colors = rec.colors if rec.colors is not None else np.zeros((0, 3), np.uint8)
    np.savez_compressed(out, points=rec.points, camera_centers=rec.camera_centers, camera_down=rec.camera_down,
                        colors=colors, registered=np.array(rec.registered))
    return out.getvalue()


@app.function(secrets=[modal.Secret.from_name("usta360-scan")])
@modal.asgi_app()
def api():
    import hmac
    import os

    from fastapi import FastAPI, Header, HTTPException, Request, Response

    web = FastAPI()

    def check(key: str | None) -> None:
        if not hmac.compare_digest((key or "").strip().encode(), os.environ["SCAN_REMOTE_KEY"].strip().encode()):
            raise HTTPException(401, "bad key")

    @web.post("/jobs")
    async def start(request: Request, max_features: int = 4096, x_scan_key: str | None = Header(None)) -> dict:
        check(x_scan_key)
        body = await request.body()
        if not body or len(body) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "frames zip missing or too large")
        call = await run_colmap.spawn.aio(body, max(1024, min(16384, max_features)))
        return {"id": call.object_id}

    @web.get("/jobs/{call_id}")
    def poll(call_id: str, x_scan_key: str | None = Header(None)) -> Response:
        check(x_scan_key)
        try:
            data = modal.FunctionCall.from_id(call_id).get(timeout=0)
        except (TimeoutError, modal.exception.TimeoutError):
            return Response('{"done": false}', media_type="application/json")
        except Exception as e:  # the COLMAP step failed: hand its code back to Render
            code = getattr(e, "code", "RECONSTRUCTION_FAILED")
            return Response(f'{{"done": true, "error": "{code}"}}', media_type="application/json", status_code=422)
        return Response(data, media_type="application/octet-stream")

    return web
