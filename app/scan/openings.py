"""Door / window detection on reconstructed walls (unscaled model units).

Each observed wall is rasterized into a (along-wall × height) grid. A doorway or window shows up as a hole in the
wall surface through which points BEHIND the wall plane were reconstructed (the next room, the street); those points are
projected onto the wall along the ray from the camera position, which is where they were seen through. Holes with
no see-through evidence are skipped: they are usually just parts of the wall the video never showed, so a closed
door flush with the wall is not detected (it looks like wall). Sizes are judged relative to the room height.
"""

from typing import Any

import cv2
import numpy as np

ROWS = 27  # height cells (~10 cm in a 2.7 m room)
MIN_FILL = 0.6  # hole cells / bounding-box cells
MIN_SEE_THROUGH = 0.25  # share of hole cells with points behind the wall
DOOR_TOP = (0.62, 0.93)  # door top as a fraction of room height
DOOR_WIDTH = (0.22, 0.75)
WINDOW_SILL_MIN = 0.2
WINDOW_TOP_MAX = 0.95
WINDOW_HEIGHT_MIN = 0.15
WINDOW_WIDTH = (0.15, 1.2)


CLOSE = np.ones((3, 3), np.uint8)  # fills single empty cells of a sparsely reconstructed wall


def _occupancy(along: np.ndarray, z: np.ndarray, cols: int, cell: float) -> np.ndarray:
    ci, ri = (along / cell).astype(int), (z / cell).astype(int)
    ok = (ci >= 0) & (ci < cols) & (ri >= 0) & (ri < ROWS)
    grid = np.zeros((ROWS, cols), dtype=bool)
    grid[ri[ok], ci[ok]] = True
    return grid


def _grids(along: np.ndarray, z: np.ndarray, d: np.ndarray, eye: tuple[float, float, float], cols: int, cell: float,
           thr: float, room_h: float) -> tuple[np.ndarray, np.ndarray]:
    """(wall-surface occupancy, see-through occupancy) boolean grids [ROWS, cols]; eye = (along, z, d) of the camera."""
    on = np.abs(d) < 2 * thr
    wall = cv2.morphologyEx(_occupancy(along[on], z[on], cols, cell).astype(np.uint8), cv2.MORPH_CLOSE, CLOSE).astype(bool)
    far = (d > 4 * thr) & (d < 1.5 * room_h)
    ea, ez, ed = eye
    s = -ed / (d[far] - ed)  # where the eye → point ray crosses the wall plane (ed < 0 < d)
    behind = _occupancy(ea + (along[far] - ea) * s, ez + (z[far] - ez) * s, cols, cell)
    return wall, behind


def _classify(r0: int, r1: int, width: float, height: float) -> str | None:
    """'door' / 'window' / None from the hole's rows (inclusive) and size, all relative to room height = 1."""
    top = (r1 + 1) / ROWS
    if r0 <= 1 and DOOR_TOP[0] <= top <= DOOR_TOP[1] and DOOR_WIDTH[0] <= width <= DOOR_WIDTH[1]:
        return "door"
    if r0 / ROWS >= WINDOW_SILL_MIN and top <= WINDOW_TOP_MAX and height >= WINDOW_HEIGHT_MIN and WINDOW_WIDTH[0] <= width <= WINDOW_WIDTH[1]:
        return "window"
    return None


def _wall_openings(wall: np.ndarray, behind: np.ndarray, cell: float, room_h: float) -> list[dict[str, float | str]]:
    holes = (~wall).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    cols = wall.shape[1]
    found: list[dict[str, float | str]] = []
    for k in range(1, n):
        c0, r0, w, h, area = (int(v) for v in stats[k])
        c1, r1 = c0 + w - 1, r0 + h - 1
        if c0 == 0 or c1 == cols - 1 or area < MIN_FILL * w * h:
            continue  # must have wall on both sides and be a compact hole
        mask = labels == k
        see_through = float((behind & mask).sum()) / area
        if see_through < MIN_SEE_THROUGH:
            continue
        kind = _classify(r0, r1, w * cell / room_h, h * cell / room_h)
        if kind is None:
            continue
        sill = 0.0 if kind == "door" else r0 * cell
        found.append({
            "kind": kind,
            "offset": (c0 + w / 2) * cell,
            "width": w * cell,
            "height": (r1 + 1) * cell - sill,
            "sillHeight": sill,
            "confidence": round(min(0.9, 0.4 + 0.5 * see_through), 3),
        })
    return found


def detect_openings(flat: np.ndarray, heights: np.ndarray, floor: float | None, ceiling: float | None,
                    poly: list[tuple[np.ndarray, int | None]], ref: np.ndarray, thr: float,
                    eye_height: float | None = None) -> list[dict[str, Any]]:
    """Openings per observed polygon edge, in model units; offset = distance from the edge start to the center.
    `ref` is a plan point inside the room (the cameras' median), `eye_height` the cameras' median height."""
    if floor is None or ceiling is None or ceiling <= floor or len(poly) < 3:
        return []
    room_h = ceiling - floor
    cell = room_h / ROWS
    z = heights - floor
    eye_z = eye_height - floor if eye_height is not None and floor < eye_height < ceiling else room_h / 2
    out: list[dict[str, Any]] = []
    for i, (a, lab) in enumerate(poly):
        if lab is None:
            continue
        b = poly[(i + 1) % len(poly)][0]
        length = float(np.linalg.norm(b - a))
        cols = int(length / cell)
        if cols < 4:
            continue
        u = (b - a) / length
        n = np.array([-u[1], u[0]])
        if (ref - a) @ n > 0:
            n = -n  # positive = outside the room
        eye_d = float((ref - a) @ n)
        if eye_d > -4 * thr:
            continue  # camera too close to this wall to tell what is behind it
        along, d = (flat - a) @ u, (flat - a) @ n
        eye = (float((ref - a) @ u), eye_z, eye_d)
        wall, behind = _grids(along, z, d, eye, cols, cell, thr, room_h)
        out.extend({"edgeIndex": i, **o} for o in _wall_openings(wall, behind, cell, room_h))
    return out
