"""Plane detection on point clouds with numpy-only RANSAC (deterministic for a given RNG seed)."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

_BATCH = 64  # RANSAC hypotheses scored per vectorized batch (bounded memory: BATCH × N floats)


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray  # unit vector (3,)
    offset: float  # plane: normal · p + offset = 0
    inliers: np.ndarray  # indices into the analysed point array
    rms: float  # RMS point-to-plane distance of the inliers


def fit_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane through ≥3 points (smallest singular vector of the centred cloud)."""
    centroid = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
    normal = vh[-1] / np.linalg.norm(vh[-1])
    return normal, float(-normal @ centroid)


def ransac_plane(points: np.ndarray, threshold: float, iterations: int, rng: np.random.Generator) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Best plane (normal, offset, inlier mask) or None when fewer than 3 points / degenerate samples only."""
    n = len(points)
    if n < 3:
        return None
    best_count = 0
    best: tuple[np.ndarray, float] | None = None
    done = 0
    while done < iterations:
        k = min(_BATCH, iterations - done)
        done += k
        idx = rng.integers(0, n, size=(k, 3))
        p0, p1, p2 = points[idx[:, 0]], points[idx[:, 1]], points[idx[:, 2]]
        normals = np.cross(p1 - p0, p2 - p0)
        norms = np.linalg.norm(normals, axis=1)
        ok = norms > 1e-12
        if not ok.any():
            continue
        normals = normals[ok] / norms[ok, None]
        offsets = -np.einsum("ij,ij->i", normals, p0[ok])
        counts = (np.abs(points @ normals.T + offsets) < threshold).sum(axis=0)
        j = int(np.argmax(counts))
        if counts[j] > best_count:
            best_count = int(counts[j])
            best = (normals[j], float(offsets[j]))
    if best is None:
        return None
    mask = np.abs(points @ best[0] + best[1]) < threshold
    if mask.sum() >= 3:  # least-squares refinement on the consensus set
        normal, offset = fit_plane(points[mask])
        refined = np.abs(points @ normal + offset) < threshold
        if refined.sum() >= mask.sum():
            return normal, offset, refined
    return best[0], best[1], mask


def extract_planes(
    points: np.ndarray,
    threshold: float,
    min_inliers: int,
    max_planes: int,
    rng: np.random.Generator,
    iterations: int = 400,
    progress: Callable[[float], None] | None = None,
) -> list[Plane]:
    """Sequential RANSAC: find the best plane, remove its inliers, repeat."""
    remaining = np.arange(len(points))
    planes: list[Plane] = []
    while len(planes) < max_planes and len(remaining) >= max(3, min_inliers):
        found = ransac_plane(points[remaining], threshold, iterations, rng)
        if found is None:
            break
        normal, offset, mask = found
        if int(mask.sum()) < min_inliers:
            break
        inl = remaining[mask]
        rms = float(np.sqrt(np.mean((points[inl] @ normal + offset) ** 2)))
        planes.append(Plane(normal=normal, offset=offset, inliers=inl, rms=rms))
        remaining = remaining[~mask]
        if progress:
            progress(len(planes) / max_planes)
    if progress:
        progress(1.0)
    return planes
