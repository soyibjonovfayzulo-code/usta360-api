"""Applies the user's known measurement to the unscaled room geometry → room JSON in meters.

The reconstruction has no absolute scale, so one real measurement is required:
  ceiling_height  floor-to-ceiling distance (needs both planes detected)
  room_length     the longer side of the room
  room_width      the shorter side of the room
"""

from typing import Any, Literal

import numpy as np

from .errors import SCALE_REFERENCE_UNAVAILABLE, PipelineError

ReferenceKind = Literal["ceiling_height", "room_length", "room_width"]
REFERENCE_KINDS: tuple[str, ...] = ("ceiling_height", "room_length", "room_width")
PREVIEW_LIMIT = 4_000
STRIP_MAX_M = 0.4  # depth of an "unknown" strip drawn inside the room along an unobserved wall span
PLAUSIBLE_HEIGHT_M = (1.8, 6.0)
PLAUSIBLE_SIDE_M = (0.8, 30.0)


def _bbox_sides(polygon: np.ndarray) -> tuple[float, float]:
    """(longer, shorter) side of the axis-aligned box — the polygon is already in the dominant-wall frame."""
    size = polygon.max(axis=0) - polygon.min(axis=0)
    return float(size.max()), float(size.min())


def measured_value(geometry: dict[str, Any], kind: str) -> float:
    """The reference quantity in reconstruction units; raises when the scan did not observe it."""
    if kind == "ceiling_height":
        height = geometry.get("height")
        if height is None or height <= 0:
            raise PipelineError(SCALE_REFERENCE_UNAVAILABLE, "ceiling or floor was not detected")
        return float(height)
    longer, shorter = _bbox_sides(np.array(geometry["polygon"], dtype=float))
    value = longer if kind == "room_length" else shorter
    if value <= 0:
        raise PipelineError(SCALE_REFERENCE_UNAVAILABLE, "room size is degenerate")
    return value


def _shoelace(poly: np.ndarray) -> float:
    return 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))


def _unknown_regions(poly: np.ndarray, edges: list[dict[str, Any]], depth: float) -> list[dict[str, Any]]:
    """Thin strips inside the room along every wall span that the video did not show."""
    regions: list[dict[str, Any]] = []
    k = len(poly)
    for i, edge in enumerate(edges):
        a, b = poly[i], poly[(i + 1) % k]
        d = b - a
        length = float(np.linalg.norm(d))
        if length <= 0:
            continue
        inward = np.array([-d[1], d[0]]) / length  # left of the edge = inside for a CCW polygon
        reason = "not_observed" if edge["wall"] is None else "low_confidence"
        for n, (t0, t1) in enumerate(edge["gaps"]):
            p0, p1 = a + d * t0, a + d * t1
            strip = [p0, p1, p1 + inward * depth, p0 + inward * depth]
            regions.append({
                "id": f"edge{i}_gap{n}",
                "edgeIndex": i,
                "polygon": [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4)} for p in strip],
                "reason": reason,
            })
    return regions


def _warnings(height: float | None, longer: float, shorter: float) -> list[str]:
    out = []
    if height is not None and not PLAUSIBLE_HEIGHT_M[0] <= height <= PLAUSIBLE_HEIGHT_M[1]:
        out.append("height_out_of_range")
    if not (PLAUSIBLE_SIDE_M[0] <= shorter and longer <= PLAUSIBLE_SIDE_M[1]):
        out.append("size_out_of_range")
    return out


def _preview(geometry: dict[str, Any], center: np.ndarray, factor: float) -> list[list[float]]:
    pts = np.array(geometry.get("preview") or [], dtype=float).reshape(-1, 3)
    if len(pts) > PREVIEW_LIMIT:
        pts = pts[np.linspace(0, len(pts) - 1, PREVIEW_LIMIT).astype(int)]
    pts = np.concatenate([(pts[:, :2] - center) * factor, pts[:, 2:] * factor], axis=1)
    return np.round(pts, 3).tolist()


def _scale_opening(o: dict[str, Any], factor: float) -> dict[str, Any]:
    sizes = {k: round(float(o[k]) * factor, 4) for k in ("offset", "width", "height", "sillHeight")}
    return {"edgeIndex": int(o["edgeIndex"]), "kind": o["kind"], **sizes, "confidence": o["confidence"]}


def scale_geometry(geometry: dict[str, Any], reference: dict[str, Any], method: str) -> tuple[dict[str, Any], list[list[float]]]:
    """(room result in meters, preview point cloud in the same frame). `method` is 'known_length' or 'ar'."""
    kind, meters = str(reference["kind"]), float(reference["meters"])
    factor = meters / measured_value(geometry, kind)
    raw = np.array(geometry["polygon"], dtype=float)
    center = (raw.max(axis=0) + raw.min(axis=0)) / 2
    poly = (raw - center) * factor
    longer, shorter = _bbox_sides(poly)
    height = geometry["height"] * factor if geometry.get("height") else None
    edges = geometry["edges"]
    walls = [
        {
            "index": i,
            "length": round(e["length"] * factor, 4),
            "observed": e["wall"] is not None,
            "coverage": e["coverage"],
            "confidence": e["confidence"],
            "gaps": e["gaps"],
        }
        for i, e in enumerate(edges)
    ]
    total = sum(w["length"] for w in walls) or 1.0
    result = {
        "polygon": [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4)} for p in poly],
        "height": round(height, 4) if height is not None else None,
        "dimensions": {"length": round(longer, 4), "width": round(shorter, 4), "height": round(height, 4) if height is not None else None},
        "area": round(abs(_shoelace(poly)), 4),
        "perimeter": round(total, 4),
        "walls": walls,
        "edgeConfidence": [w["confidence"] for w in walls],  # app contract (RoomScanResult)
        "scaleMethod": method,
        "confidence": round(sum(w["confidence"] * w["length"] for w in walls) / total, 3),
        "unknownRegions": _unknown_regions(poly, edges, min(STRIP_MAX_M, 0.15 * shorter)),
        "colors": geometry.get("colors"),
        "openings": [_scale_opening(o, factor) for o in geometry.get("openings") or []],
        "openingsDetected": "openings" in geometry,  # only open doorways / windows with something visible behind
        "scale": {"method": method, "reference": kind, "meters": meters, "factor": factor},
        "planes": geometry.get("planes", {}),
        "warnings": _warnings(height, longer, shorter),
    }
    return result, _preview(geometry, center, factor)
