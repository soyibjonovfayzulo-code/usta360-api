"""OpenCV video validation, keyframe extraction and per-frame analysis (real work, real progress)."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import (
    TOO_FEW_SHARP_FRAMES,
    TOO_LITTLE_TEXTURE,
    VIDEO_RESOLUTION_TOO_LOW,
    VIDEO_TOO_LONG,
    VIDEO_TOO_SHORT,
    VIDEO_UNREADABLE,
    JobCancelled,
    PipelineError,
)

Progress = Callable[[float], None]
Cancelled = Callable[[], bool]

MOTION_SIZE = 160  # width of the tiny grayscale image used to measure motion between frames
SHARP_SIZE = 640  # width used for the Laplacian-variance sharpness measure
MOTION_MIN = 0.035  # mean abs difference (0..1) from the last keyframe before a frame becomes a candidate
MOTION_MAX = 0.12  # beyond this the overlap gets too small: emit the best candidate now
WINDOW = 8  # max candidates collected before one is emitted
BLUR_FLOOR = 25.0  # Laplacian variance below this is treated as motion blur
MIN_KEYFRAMES = 8
MIN_TEXTURED_FRAMES = 8
MIN_ORB_KEYPOINTS = 150


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int
    duration: float

    def as_dict(self) -> dict[str, float | int]:
        return {"width": self.width, "height": self.height, "fps": round(self.fps, 3), "frames": self.frames, "duration": round(self.duration, 3)}


def _check(cancelled: Cancelled) -> None:
    if cancelled():
        raise JobCancelled()


def probe_video(path: Path, progress: Progress, cancelled: Cancelled) -> VideoInfo:
    """Decodes the whole stream once (container frame counts are unreliable for phone/WebM videos)."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise PipelineError(VIDEO_UNREADABLE, "container or codec not supported")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = height = 0
        count = 0
        last_ms = 0.0
        while True:
            if not cap.grab():
                break
            if count == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    raise PipelineError(VIDEO_UNREADABLE, "first frame cannot be decoded")
                height, width = frame.shape[:2]
            count += 1
            last_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if count % 30 == 0:
                _check(cancelled)
                if declared > 0:
                    progress(min(0.99, count / declared))
        if count == 0:
            raise PipelineError(VIDEO_UNREADABLE, "no decodable frames")
        valid_fps = fps if 1.0 <= fps <= 240.0 else 0.0
        duration = last_ms / 1000.0 if last_ms > 0 else (count / valid_fps if valid_fps else 0.0)
        if valid_fps == 0.0 and duration > 0:
            valid_fps = count / duration
        progress(1.0)
        return VideoInfo(width=width, height=height, fps=valid_fps, frames=count, duration=duration)
    finally:
        cap.release()


def validate_info(info: VideoInfo, min_s: float, max_s: float, min_short_side: int) -> None:
    if info.duration < min_s:
        raise PipelineError(VIDEO_TOO_SHORT, f"{info.duration:.1f}s < {min_s:.0f}s")
    if info.duration > max_s:
        raise PipelineError(VIDEO_TOO_LONG, f"{info.duration:.1f}s > {max_s:.0f}s")
    if min(info.width, info.height) < min_short_side:
        raise PipelineError(VIDEO_RESOLUTION_TOO_LOW, f"{info.width}x{info.height}")


def _resize_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def _limit_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    k = max_side / s
    return cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(_resize_width(gray, SHARP_SIZE), cv2.CV_64F).var())


def motion(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(cv2.absdiff(a, b))) / 255.0


@dataclass
class _Candidate:
    index: int
    time: float
    sharp: float
    tiny: np.ndarray
    image: np.ndarray


def select_keyframes(path: Path, out_dir: Path, *, max_frames: int, max_side: int, total_frames: int, progress: Progress, cancelled: Cancelled) -> list[dict[str, float]]:
    """Picks sharp frames with enough (but not too little) overlap between neighbours; writes JPEGs.

    A frame becomes a candidate once it moved MOTION_MIN away from the last keyframe; the sharpest
    candidate of the window is emitted when motion reaches MOTION_MAX or the window is full.
    Blurry frames (Laplacian variance < BLUR_FLOOR) are never emitted.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise PipelineError(VIDEO_UNREADABLE, "cannot reopen video")
    chosen: list[_Candidate] = []
    window: list[_Candidate] = []
    last_tiny: np.ndarray | None = None
    index = -1

    def emit() -> None:
        nonlocal window, last_tiny
        sharp = [c for c in window if c.sharp >= BLUR_FLOOR]
        if sharp:
            best = max(sharp, key=lambda c: c.sharp)
            chosen.append(best)
            last_tiny = best.tiny
        window = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            index += 1
            if index % 15 == 0:
                _check(cancelled)
                if total_frames > 0:
                    progress(min(0.99, index / total_frames))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            tiny = _resize_width(gray, MOTION_SIZE)
            cand = _Candidate(index, float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0, sharpness(gray), tiny, frame)
            if last_tiny is None:
                window.append(cand)
                if len(window) >= 3:  # first keyframe: sharpest of the first few frames
                    emit()
                continue
            m = motion(tiny, last_tiny)
            if m >= MOTION_MIN:
                window.append(cand)
            if window and (m >= MOTION_MAX or len(window) >= WINDOW):
                emit()
        if window:
            emit()
    finally:
        cap.release()
    if len(chosen) > max_frames:
        picks = np.linspace(0, len(chosen) - 1, max_frames).round().astype(int)
        chosen = [chosen[i] for i in sorted(set(picks.tolist()))]
    if len(chosen) < MIN_KEYFRAMES:
        raise PipelineError(TOO_FEW_SHARP_FRAMES, f"{len(chosen)} keyframes")
    result = []
    for n, c in enumerate(chosen):
        name = f"frame_{n:05d}.jpg"
        cv2.imwrite(str(out_dir / name), _limit_side(c.image, max_side), [cv2.IMWRITE_JPEG_QUALITY, 92])
        result.append({"file": name, "index": c.index, "time": round(c.time, 3), "sharpness": round(c.sharp, 1)})
    progress(1.0)
    return result


def analyze_frames(frames_dir: Path, frames: list[dict[str, float]], progress: Progress, cancelled: Cancelled) -> dict[str, float]:
    """Counts ORB features per keyframe: walls without texture cannot be reconstructed, so fail early."""
    orb = cv2.ORB_create(nfeatures=2000)
    counts: list[int] = []
    for i, f in enumerate(frames):
        _check(cancelled)
        img = cv2.imread(str(frames_dir / str(f["file"])), cv2.IMREAD_GRAYSCALE)
        counts.append(len(orb.detect(_resize_width(img, 960), None)) if img is not None else 0)
        progress((i + 1) / len(frames))
    textured = sum(1 for c in counts if c >= MIN_ORB_KEYPOINTS)
    if textured < MIN_TEXTURED_FRAMES:
        raise PipelineError(TOO_LITTLE_TEXTURE, f"{textured} textured frames")
    return {"keyframes": len(frames), "texturedFrames": textured, "medianFeatures": float(np.median(counts))}
