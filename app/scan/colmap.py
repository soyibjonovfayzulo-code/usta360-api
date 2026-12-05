"""COLMAP CLI driver: feature extraction → sequential matching → incremental mapping (→ optional dense).

Progress comes from COLMAP's own log lines (files processed, images matched, images registered).
"""

import logging
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .errors import RECONSTRUCTION_ENGINE_MISSING, RECONSTRUCTION_FAILED, RECONSTRUCTION_TIMEOUT, JobCancelled, PipelineError

Progress = Callable[[float], None]
Cancelled = Callable[[], bool]

_RE_EXTRACT = re.compile(r"Processed file \[(\d+)/(\d+)\]")
_RE_MATCH = re.compile(r"Matching image \[(\d+)/(\d+)\]")
_RE_REGISTER = re.compile(r"Registering image #\d+ \((\d+)\)")
_MIN_POINTS = 200
_log = logging.getLogger("usta360.scan")


@dataclass(frozen=True)
class Reconstruction:
    points: np.ndarray  # (N, 3) float64, arbitrary scale
    camera_centers: np.ndarray  # (M, 3)
    camera_down: np.ndarray  # (M, 3) world direction of each image's "down" (+y in camera coordinates)
    registered: int
    dense: bool
    colors: np.ndarray | None = None  # (N, 3) uint8 RGB aligned with points (sparse model only)


def find_colmap(configured: str) -> str | None:
    """The configured executable if it exists, else `colmap` on PATH, else None."""
    if configured:
        p = Path(configured)
        return str(p) if p.is_file() else None
    return shutil.which("colmap")


@lru_cache(maxsize=4)
def _gpu_option_prefix(exe: str) -> tuple[str, str]:
    """COLMAP ≥3.12 renamed SiftExtraction/SiftMatching.use_gpu to FeatureExtraction/FeatureMatching.use_gpu."""
    try:
        out = subprocess.run([exe, "feature_extractor", "-h"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    if "FeatureExtraction.use_gpu" in out:
        return "FeatureExtraction", "FeatureMatching"
    return "SiftExtraction", "SiftMatching"


def _run(cmd: list[str], on_line: Callable[[str], None], cancelled: Cancelled, deadline: float) -> None:
    started = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    reason: list[str] = []

    def watch() -> None:
        while proc.poll() is None:
            if cancelled():
                reason.append("cancelled")
                proc.kill()
                return
            if time.monotonic() > deadline:
                reason.append("timeout")
                proc.kill()
                return
            time.sleep(0.5)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        tail = (tail + [line.rstrip()])[-15:]
        on_line(line)
    proc.wait()
    watcher.join(timeout=2)
    _log.info("colmap %s took %.1fs", cmd[1], time.monotonic() - started)
    if "cancelled" in reason:
        raise JobCancelled()
    if "timeout" in reason:
        raise PipelineError(RECONSTRUCTION_TIMEOUT, cmd[1])
    if proc.returncode != 0:
        raise PipelineError(RECONSTRUCTION_FAILED, f"{cmd[1]} exited {proc.returncode}: {' | '.join(tail[-5:])}")


def _quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def parse_images_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Camera centers C = -Rᵀt and world "down" vectors Rᵀ·(0,1,0) from COLMAP images.txt
    (every other line holds 2D points)."""
    centers = []
    downs = []
    lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln and not ln.startswith("#")]
    for ln in lines[::2]:
        parts = ln.split()
        if len(parts) < 9:
            continue
        qw, qx, qy, qz, tx, ty, tz = (float(v) for v in parts[1:8])
        r = _quat_to_rot(qw, qx, qy, qz)
        centers.append(-r.T @ np.array([tx, ty, tz]))
        downs.append(r.T @ np.array([0.0, 1.0, 0.0]))
    return np.array(centers, dtype=np.float64).reshape(-1, 3), np.array(downs, dtype=np.float64).reshape(-1, 3)


def parse_points_txt(path: Path) -> np.ndarray:
    pts = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) >= 4:
            pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return np.array(pts, dtype=np.float64).reshape(-1, 3)


def parse_points_rgb(path: Path) -> np.ndarray:
    """RGB (uint8) of each point in points3D.txt, in the same order as parse_points_txt."""
    rgb = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) >= 7:
            rgb.append((int(parts[4]), int(parts[5]), int(parts[6])))
    return np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def parse_ply_xyz(path: Path) -> np.ndarray:
    """Reads x,y,z from COLMAP's binary little-endian fused.ply (float x y z [nx ny nz] uchar r g b)."""
    with path.open("rb") as f:
        header: list[str] = []
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            header.append(line)
            if line == "end_header" or not line:
                break
        count = next(int(h.split()[-1]) for h in header if h.startswith("element vertex"))
        props = [h.split() for h in header if h.startswith("property")]
        sizes = {"float": 4, "double": 8, "uchar": 1, "uint8": 1, "float32": 4}
        dtype = np.dtype([(p[2], "<" + {"float": "f4", "float32": "f4", "double": "f8"}.get(p[1], "u1")) for p in props])
        if any(p[1] not in sizes for p in props):
            raise PipelineError(RECONSTRUCTION_FAILED, "unexpected PLY layout")
        data = np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count)
    return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)


def reconstruct(exe: str | None, frames_dir: Path, work: Path, *, use_gpu: bool, dense: bool, timeout_s: int, threads: int = 2, max_features: int = 4096, progress: Progress, cancelled: Cancelled) -> Reconstruction:
    if not exe:
        raise PipelineError(RECONSTRUCTION_ENGINE_MISSING, "COLMAP_PATH is not set and colmap is not on PATH")
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    sparse = work / "sparse"
    sparse.mkdir(exist_ok=True)
    deadline = time.monotonic() + timeout_s
    total = max(1, len(list(frames_dir.glob("*.jpg"))))
    ext_opt, match_opt = _gpu_option_prefix(exe)
    gpu = "1" if use_gpu else "0"

    def ranged(lo: float, hi: float, rx: re.Pattern[str], use_total: bool = False) -> Callable[[str], None]:
        def on_line(line: str) -> None:
            m = rx.search(line)
            if m:
                done = int(m.group(1))
                of = total if use_total else max(1, int(m.group(2)))
                progress(lo + (hi - lo) * min(1.0, done / of))

        return on_line

    _run([exe, "feature_extractor", "--database_path", str(db), "--image_path", str(frames_dir),
          "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "SIMPLE_RADIAL",
          f"--{ext_opt}.use_gpu", gpu, f"--{ext_opt}.num_threads", str(threads),
          "--SiftExtraction.max_num_features", str(max_features),
          # no 2x upsampling: ~4x less work; its tiny-scale features are the ones the cap drops anyway
          "--SiftExtraction.first_octave", "0"], ranged(0.0, 0.3, _RE_EXTRACT), cancelled, deadline)
    _run([exe, "sequential_matcher", "--database_path", str(db), "--SequentialMatching.overlap", "10",
          f"--{match_opt}.use_gpu", gpu, f"--{match_opt}.num_threads", str(threads)], ranged(0.3, 0.55, _RE_MATCH), cancelled, deadline)
    _run([exe, "mapper", "--database_path", str(db), "--image_path", str(frames_dir), "--output_path", str(sparse),
          "--Mapper.num_threads", str(threads)],
         ranged(0.55, 0.9, _RE_REGISTER, use_total=True), cancelled, deadline)

    best: tuple[np.ndarray, np.ndarray, np.ndarray, Path, np.ndarray] | None = None
    for model in sorted(p for p in sparse.iterdir() if p.is_dir()):
        txt = work / f"txt_{model.name}"
        txt.mkdir(exist_ok=True)
        _run([exe, "model_converter", "--input_path", str(model), "--output_path", str(txt), "--output_type", "TXT"], lambda _l: None, cancelled, deadline)
        cams, downs = parse_images_txt(txt / "images.txt")
        if best is None or len(cams) > len(best[1]):
            best = (parse_points_txt(txt / "points3D.txt"), cams, downs, model, parse_points_rgb(txt / "points3D.txt"))
    if best is None or len(best[0]) < _MIN_POINTS:
        raise PipelineError(RECONSTRUCTION_FAILED, "no usable sparse model (too little overlap or texture)")
    progress(0.92)
    points, cams, downs, model, colors = best
    used_dense = False
    if dense:
        try:
            dense_dir = work / "dense"
            _run([exe, "image_undistorter", "--image_path", str(frames_dir), "--input_path", str(model), "--output_path", str(dense_dir)], lambda _l: None, cancelled, deadline)
            _run([exe, "patch_match_stereo", "--workspace_path", str(dense_dir)], lambda _l: None, cancelled, deadline)
            fused = dense_dir / "fused.ply"
            _run([exe, "stereo_fusion", "--workspace_path", str(dense_dir), "--output_path", str(fused)], lambda _l: None, cancelled, deadline)
            dense_points = parse_ply_xyz(fused)
            if len(dense_points) > len(points):
                points, used_dense, colors = dense_points, True, None
        except PipelineError:
            used_dense = False  # dense needs CUDA; the sparse model is still valid
    progress(1.0)
    return Reconstruction(points=points, camera_centers=cams, camera_down=downs, registered=len(cams), dense=used_dense,
                          colors=colors if colors is not None and len(colors) == len(points) else None)
