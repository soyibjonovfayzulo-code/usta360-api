"""Room geometry from a (scale-free) point cloud: up axis, floor/ceiling, wall lines, room polygon, coverage.

All values here are in reconstruction units; result.py applies the user's scale reference.
Limitations (documented in docs/SCAN.md): the polygon is the convex intersection of the bounding wall
half-planes, so L-shaped rooms are approximated by their convex hull; doorways and windows are found as see-through wall holes (openings.py).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import INSUFFICIENT_GEOMETRY, PipelineError
from .openings import detect_openings
from .planes import Plane, extract_planes

COS_PARALLEL = float(np.cos(np.radians(15)))  # plane normal within 15° of up → horizontal plane
SIN_VERTICAL = float(np.sin(np.radians(15)))  # within 15° of horizontal → wall
SNAP_DEG = 12.0  # walls within 12° of the dominant axes are snapped (rectilinear fit)
BEYOND_FRACTION = 0.10  # > 10 % of points behind a vertical plane → it is not a bounding wall
MAX_POINTS = 60_000
PREVIEW_POINTS = 8_000
MAX_PLANES = 12

Geometry = dict[str, Any]
Labeled = list[tuple[np.ndarray, int | None]]  # polygon vertices; label = wall index of the edge starting here


@dataclass(frozen=True)
class Cloud:
    points: np.ndarray  # cleaned (N, 3)
    threshold: float  # RANSAC inlier distance (1.2 % of the cloud diagonal)
    diag: float
    colors: np.ndarray | None = None  # (N, 3) uint8 aligned with points


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _clean_index(points: np.ndarray, max_points: int = MAX_POINTS) -> np.ndarray:
    """Indices kept by clean_points (so per-point data such as colors stays aligned)."""
    idx = np.flatnonzero(np.isfinite(points).all(axis=1))
    if len(idx) < 10:
        return idx
    pts = points[idx]
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    pad = (hi - lo) * 0.1
    idx = idx[((pts >= lo - pad) & (pts <= hi + pad)).all(axis=1)]
    if len(idx) > max_points:
        idx = idx[np.linspace(0, len(idx) - 1, max_points).astype(int)]
    return idx


def clean_points(points: np.ndarray, max_points: int = MAX_POINTS) -> np.ndarray:
    """Drops non-finite values and far outliers (outside the 1–99 % box + 10 %), deterministic subsample."""
    return points[_clean_index(points, max_points)]


def prepare_cloud(points: np.ndarray, colors: np.ndarray | None = None) -> Cloud:
    raw = np.asarray(points, dtype=np.float64)
    idx = _clean_index(raw)
    pts = raw[idx]
    cols = colors[idx] if colors is not None and len(colors) == len(raw) else None
    if len(pts) < 100:
        raise PipelineError(INSUFFICIENT_GEOMETRY, f"only {len(pts)} points")
    diag = float(np.linalg.norm(np.percentile(pts, 99, axis=0) - np.percentile(pts, 1, axis=0)))
    if diag <= 0:
        raise PipelineError(INSUFFICIENT_GEOMETRY, "degenerate point cloud")
    return Cloud(points=pts, threshold=0.012 * diag, diag=diag, colors=cols)


def detect_planes(cloud: Cloud, seed: int = 7, progress: Callable[[float], None] | None = None) -> list[Plane]:
    """Sequential RANSAC on the cleaned cloud (deterministic for a given seed)."""
    min_inliers = max(40, int(0.02 * len(cloud.points)))
    return extract_planes(cloud.points, cloud.threshold, min_inliers, MAX_PLANES, np.random.default_rng(seed), progress=progress)


def estimate_up(planes: list[Plane], points: np.ndarray, prior: np.ndarray | None) -> np.ndarray:
    """Up = best-supported plane normal near the prior (camera gravity); without a prior, the plane
    normal along which the cloud is thinnest (rooms are usually wider than they are tall)."""
    if prior is not None and np.linalg.norm(prior) > 1e-9:
        prior = _unit(prior)
        near = [p for p in planes if abs(p.normal @ prior) > np.cos(np.radians(20))]
        if not near:
            return prior
        best = max(near, key=lambda p: len(p.inliers))
        return best.normal if best.normal @ prior > 0 else -best.normal

    def extent(n: np.ndarray) -> float:
        h = points @ n
        return float(np.percentile(h, 99) - np.percentile(h, 1))

    if not planes:
        raise PipelineError(INSUFFICIENT_GEOMETRY, "no planes detected")
    return min((p.normal for p in planes), key=extent)


def camera_prior(cam_down: np.ndarray | None, cam_centers: np.ndarray | None) -> np.ndarray | None:
    """Up direction suggested by the cameras: mean of their "down" vectors, else the normal of a planar trajectory."""
    if cam_down is not None and len(cam_down) >= 3:
        mean = cam_down.mean(axis=0)
        if np.linalg.norm(mean) > 0.5:  # cameras agree on "down" (handheld video)
            return -_unit(mean)
    if cam_centers is not None and len(cam_centers) >= 5:
        centred = cam_centers - cam_centers.mean(axis=0)
        w, v = np.linalg.eigh(centred.T @ centred)
        if w[0] < 0.25 * w[1]:  # trajectory is roughly planar (walking at constant height)
            return v[:, 0]
    return None


def _floor_ceiling(points: np.ndarray, horizontal: list[Plane], up: np.ndarray, cam_h: float | None, thr: float) -> tuple[float | None, float | None]:
    levels = sorted(float(np.median(points[p.inliers] @ up)) for p in horizontal)
    if not levels:
        return None, None
    if len(levels) >= 2 and levels[-1] - levels[0] > 5 * thr:
        floor, ceiling = levels[0], levels[-1]
        if cam_h is not None and not (floor < cam_h < ceiling):
            return (floor, None) if cam_h > floor else (None, ceiling)
        return floor, ceiling
    only = levels[0]
    below = cam_h is not None and only < cam_h
    if cam_h is None:
        below = float(np.mean(points @ up > only)) > 0.5
    return (only, None) if below else (None, only)


def _clip(poly: Labeled, n: np.ndarray, c: float, label: int | None) -> Labeled:
    """Sutherland–Hodgman against n·p ≥ c; each vertex carries the label of the edge that starts at it."""
    out: Labeled = []
    k = len(poly)
    for i in range(k):
        p, lab = poly[i]
        q, _ = poly[(i + 1) % k]
        fp, fq = float(n @ p - c), float(n @ q - c)
        p_in, q_in = fp >= -1e-12, fq >= -1e-12
        if p_in:
            out.append((p, lab))
        if p_in != q_in:
            x = p + (q - p) * (fp / (fp - fq))
            out.append((x, label) if p_in else (x, lab))
    return out


def _dedupe(poly: Labeled, tol: float) -> Labeled:
    out: Labeled = []
    for p, lab in poly:
        if out and np.linalg.norm(p - out[-1][0]) < tol:
            out[-1] = (out[-1][0], lab)  # zero-length edge: keep the following edge's label
            continue
        out.append((p, lab))
    if len(out) > 1 and np.linalg.norm(out[0][0] - out[-1][0]) < tol:
        out.pop()
    return out


def _coverage(pts2: np.ndarray, a: np.ndarray, b: np.ndarray, bins: int) -> tuple[float, list[list[float]]]:
    """Fraction of edge bins with supporting points + uncovered spans as [t0, t1] fractions of the edge."""
    length = float(np.linalg.norm(b - a))
    t = (pts2 - a) @ ((b - a) / length) / length
    t = t[(t >= 0) & (t <= 1)]
    counts = np.histogram(t, bins=bins, range=(0.0, 1.0))[0]
    need = max(3.0, 0.15 * len(t) / bins)
    covered = counts >= need
    spans: list[list[float]] = []
    for i, ok in enumerate(covered):
        if ok:
            continue
        if spans and abs(spans[-1][1] - i / bins) < 1e-9:
            spans[-1][1] = (i + 1) / bins
        else:
            spans.append([i / bins, (i + 1) / bins])
    return float(covered.mean()), spans


def _plan_frame(up: np.ndarray, walls: list[Plane]) -> np.ndarray:
    """3×2 projection onto the floor plane, rotated so the dominant wall directions are the x/y axes."""
    axis = np.eye(3)[int(np.argmin(np.abs(up)))]
    e1 = _unit(np.cross(up, axis))
    e2 = np.cross(up, e1)
    basis = np.stack([e1, e2], axis=1)
    weights = np.array([len(w.inliers) for w in walls], dtype=float)
    ang = np.array([np.arctan2(*(_unit(w.normal @ basis)[::-1])) for w in walls])
    # 4θ folds the four axis-aligned directions together → robust dominant angle
    phi = float(np.arctan2((weights * np.sin(4 * ang)).sum(), (weights * np.cos(4 * ang)).sum()) / 4)
    rot = np.array([[np.cos(-phi), -np.sin(-phi)], [np.sin(-phi), np.cos(-phi)]])
    return basis @ rot.T


def _select_walls(walls: list[Plane], cloud: Cloud, plan: np.ndarray, flat: np.ndarray, band: np.ndarray, ref: np.ndarray) -> list[dict[str, Any]]:
    """Bounding wall lines (n·p ≥ c faces the room), snapped to the dominant axes, duplicates merged."""
    thr = cloud.threshold
    kept: list[dict[str, Any]] = []
    for w in sorted(walls, key=lambda w: -len(w.inliers)):
        n2 = _unit(w.normal @ plan)
        a = np.degrees(np.arctan2(n2[1], n2[0]))
        snapped = round(a / 90) * 90
        if abs(a - snapped) <= SNAP_DEG:
            n2 = np.array([np.cos(np.radians(snapped)), np.sin(np.radians(snapped))])
        inl = flat[w.inliers]
        c = float(np.median(inl @ n2))
        if n2 @ ref - c < 0:
            n2, c = -n2, -c
        if float(np.mean(flat[band] @ n2 - c < -3 * thr)) > BEYOND_FRACTION:
            continue  # furniture face or re-entrant wall: room continues behind it
        if any(k["n"] @ n2 > np.cos(np.radians(10)) and abs(k["c"] - c) < 4 * thr for k in kept):
            continue
        kept.append({"n": n2, "c": c, "pts": inl, "rms": w.rms})
    return kept


def _room_polygon(kept: list[dict[str, Any]], observed: np.ndarray, cloud: Cloud) -> Labeled:
    thr = cloud.threshold
    lo, hi = observed.min(axis=0) - thr, observed.max(axis=0) + thr  # + thr: noisy wall points must not cut corners
    span = hi - lo
    big_lo, big_hi = lo - span, hi + span
    poly: Labeled = [
        (np.array([big_lo[0], big_lo[1]]), None), (np.array([big_hi[0], big_lo[1]]), None),
        (np.array([big_hi[0], big_hi[1]]), None), (np.array([big_lo[0], big_hi[1]]), None),
    ]
    for i, k in enumerate(kept):
        poly = _clip(poly, k["n"], k["c"], i)
    # sides without an observed wall are closed at the extent of the observed points (marked unknown later)
    for n, c in ((np.array([1.0, 0.0]), lo[0]), (np.array([-1.0, 0.0]), -hi[0]), (np.array([0.0, 1.0]), lo[1]), (np.array([0.0, -1.0]), -hi[1])):
        poly = _clip(poly, n, float(c), None)
    if len(poly) < 3:
        raise PipelineError(INSUFFICIENT_GEOMETRY, "walls do not enclose a room")
    poly = _dedupe(poly, 1e-6 * cloud.diag)
    xy = np.array([p for p, _ in poly])
    signed = 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    if signed < 0:  # counter-clockwise; edge i (vertex i → i+1) keeps its label after reversal
        labels = [lab for _, lab in poly]
        k = len(poly)
        poly = [(poly[k - 1 - j][0], labels[(k - 2 - j) % k]) for j in range(k)]
    if sum(1 for _, lab in poly if lab is not None) < 3:
        raise PipelineError(INSUFFICIENT_GEOMETRY, "fewer than 3 walls were observed")
    return poly


def _edges(poly: Labeled, kept: list[dict[str, Any]], thr: float) -> list[dict[str, Any]]:
    perimeter = sum(float(np.linalg.norm(poly[(i + 1) % len(poly)][0] - p)) for i, (p, _) in enumerate(poly))
    edges = []
    for i, (a, lab) in enumerate(poly):
        b = poly[(i + 1) % len(poly)][0]
        length = float(np.linalg.norm(b - a))
        if lab is None:
            edges.append({"wall": None, "length": length, "coverage": 0.0, "confidence": 0.0, "gaps": [[0.0, 1.0]]})
            continue
        bins = int(np.clip(round(length / (perimeter / 48)), 3, 24))
        cov, gaps = _coverage(kept[lab]["pts"], a, b, bins)
        fit = float(np.clip(1 - kept[lab]["rms"] / (2 * thr), 0.5, 1.0))
        edges.append({"wall": lab, "length": length, "coverage": round(cov, 3), "confidence": round(cov * fit, 3), "gaps": gaps})
    return edges


MIN_COLOR_POINTS = 30


def _hex_median(rgb: np.ndarray) -> str | None:
    """Median color as '#rrggbb' (robust to highlights/shadows); None with too few samples."""
    if len(rgb) < MIN_COLOR_POINTS:
        return None
    r, g, b = (int(round(v)) for v in np.median(rgb.astype(np.float64), axis=0))
    return f"#{r:02x}{g:02x}{b:02x}"


def _edge_distance(pts2: np.ndarray, poly2: np.ndarray) -> np.ndarray:
    """Distance of each 2D point to the nearest edge of a closed polygon."""
    a, b = poly2, np.roll(poly2, -1, axis=0)
    ab = b - a
    ap = pts2[:, None, :] - a[None]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(ap - t[..., None] * ab, axis=-1).min(axis=1)


def surface_colors(cloud: Cloud, heights: np.ndarray, floor: float | None, ceiling: float | None,
                   flat: np.ndarray, band: np.ndarray, poly: Labeled) -> dict[str, str | None] | None:
    """Measured wall/floor/ceiling colors from the reconstructed points (lighting shifts them; approximate)."""
    if cloud.colors is None or len(poly) < 3:
        return None
    c, thr = cloud.colors, cloud.threshold
    near_wall = np.zeros(len(c), dtype=bool)
    near_wall[band] = _edge_distance(flat[band], np.array([p for p, _ in poly])) < 2 * thr
    return {
        "wall": _hex_median(c[near_wall]),
        "floor": _hex_median(c[np.abs(heights - floor) < thr]) if floor is not None else None,
        "ceiling": _hex_median(c[np.abs(heights - ceiling) < thr]) if ceiling is not None else None,
    }


def build_room(
    cloud: Cloud,
    planes: list[Plane],
    cam_centers: np.ndarray | None = None,
    cam_down: np.ndarray | None = None,
    up_hint: np.ndarray | None = None,
) -> Geometry:
    """Floor/ceiling levels, wall lines, room polygon, per-edge coverage and a preview cloud (unscaled)."""
    pts, thr = cloud.points, cloud.threshold
    up = estimate_up(planes, pts, up_hint if up_hint is not None else camera_prior(cam_down, cam_centers))
    has_cams = cam_centers is not None and len(cam_centers) > 0
    cam_h = float(np.median(cam_centers @ up)) if has_cams else None
    horizontal = [p for p in planes if abs(p.normal @ up) > COS_PARALLEL]
    vertical = [p for p in planes if abs(p.normal @ up) < SIN_VERTICAL]
    if not vertical:
        raise PipelineError(INSUFFICIENT_GEOMETRY, "no walls detected")
    floor, ceiling = _floor_ceiling(pts, horizontal, up, cam_h, thr)

    heights = pts @ up
    band = np.ones(len(pts), dtype=bool)
    if floor is not None and ceiling is not None:
        margin = 0.1 * (ceiling - floor)
        band = (heights > floor + margin) & (heights < ceiling - margin)
    plan = _plan_frame(up, vertical)
    flat = pts @ plan
    ref = np.median(cam_centers @ plan if has_cams else flat[band], axis=0)  # a point inside the room
    kept = _select_walls(vertical, cloud, plan, flat, band, ref)
    poly = _room_polygon(kept, flat[band], cloud)

    sample = pts[np.linspace(0, len(pts) - 1, min(PREVIEW_POINTS, len(pts))).astype(int)]
    base = floor if floor is not None else float(np.percentile(heights, 1))
    preview = np.concatenate([sample @ plan, (sample @ up - base)[:, None]], axis=1)
    return {
        "polygon": [[float(p[0]), float(p[1])] for p, _ in poly],
        "edges": _edges(poly, kept, thr),
        "height": (ceiling - floor) if floor is not None and ceiling is not None else None,
        "planes": {"total": len(planes), "walls": len(kept), "floor": floor is not None, "ceiling": ceiling is not None},
        "points": len(pts),
        "preview": np.round(preview, 5).tolist(),
        "colors": surface_colors(cloud, heights, floor, ceiling, flat, band, poly),
        "openings": detect_openings(flat, heights, floor, ceiling, poly, ref, thr, cam_h),
    }


def analyze_room(
    points: np.ndarray,
    cam_centers: np.ndarray | None = None,
    cam_down: np.ndarray | None = None,
    up_hint: np.ndarray | None = None,
    seed: int = 7,
    colors: np.ndarray | None = None,
) -> Geometry:
    """detect_planes + build_room in one call (tests, scripts)."""
    cloud = prepare_cloud(points, colors)
    return build_room(cloud, detect_planes(cloud, seed), cam_centers, cam_down, up_hint)
