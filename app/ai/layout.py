"""Geometry validation of AI Architect concepts. Pure functions; returns human-readable issue lists
that are fed back to Claude for a single repair round."""

import re

from .schemas import ArchitectHints, Concept, FloorPlan, RoomRect

EPS = 0.05  # coordinate tolerance (m)
OVERLAP_TOLERANCE_M2 = 0.1
MIN_FOOTPRINT, MAX_FOOTPRINT = 4.0, 60.0
MIN_HEIGHT, MAX_HEIGHT = 2.4, 4.5
MIN_ROOM_SIDE = 0.9
MAX_OUTSIDE = 2.5  # balconies/terraces may extend this far outside the footprint
MIN_COVERAGE = 0.7  # rooms must cover this share of the footprint
AREA_TOLERANCE = 0.25  # ±25 % of the requested total area
OUTDOOR = {"balcony", "terrace"}
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _overlap(a: RoomRect, b: RoomRect) -> float:
    w = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    d = min(a.y + a.depth, b.y + b.depth) - max(a.y, b.y)
    return w * d if w > 0 and d > 0 else 0.0


def _touches_side(r: RoomRect, f: FloorPlan, side: str) -> bool:
    return {
        "north": abs(r.y) <= EPS or r.y < 0,
        "south": r.y + r.depth >= f.footprint_depth - EPS,
        "west": abs(r.x) <= EPS or r.x < 0,
        "east": r.x + r.width >= f.footprint_width - EPS,
    }[side]


def _room_issues(f: FloorPlan, tag: str) -> list[str]:
    issues: list[str] = []
    names = [r.name.strip() for r in f.rooms]
    if not f.rooms:
        issues.append(f"{tag}: no rooms")
    if len(set(names)) != len(names):
        issues.append(f"{tag}: room names must be unique within a floor")
    for r in f.rooms:
        if r.width < MIN_ROOM_SIDE or r.depth < MIN_ROOM_SIDE:
            issues.append(f"{tag} room '{r.name}': each side must be at least {MIN_ROOM_SIDE} m")
        slack = MAX_OUTSIDE if r.kind in OUTDOOR else EPS
        if r.x < -slack or r.y < -slack or r.x + r.width > f.footprint_width + slack or r.y + r.depth > f.footprint_depth + slack:
            issues.append(f"{tag} room '{r.name}' lies outside the footprint {f.footprint_width}x{f.footprint_depth} m")
    for i, a in enumerate(f.rooms):
        for b in f.rooms[i + 1:]:
            if _overlap(a, b) > OVERLAP_TOLERANCE_M2:
                issues.append(f"{tag}: rooms '{a.name}' and '{b.name}' overlap")
    indoor = sum(r.width * r.depth for r in f.rooms if r.kind not in OUTDOOR)
    footprint = f.footprint_width * f.footprint_depth
    if footprint > 0 and indoor < MIN_COVERAGE * footprint:
        issues.append(f"{tag}: rooms cover only {indoor:.0f} of {footprint:.0f} m² footprint; fill the plan (corridors/halls are rooms)")
    return issues


def _opening_issues(f: FloorPlan, tag: str) -> list[str]:
    issues: list[str] = []
    rooms = {r.name.strip(): r for r in f.rooms}
    for d in f.doors:
        ends = [d.from_room.strip(), d.to_room.strip()]
        unknown = [n for n in ends if n != "outside" and n not in rooms]
        if unknown:
            issues.append(f"{tag} door references unknown room(s) {unknown}")
        if ends[0] == ends[1] or ends[0] == "outside":
            issues.append(f"{tag} door from '{ends[0]}' to '{ends[1]}': from_room must be a room and differ from to_room")
        if not 0.6 <= d.width <= 2.5:
            issues.append(f"{tag} door width {d.width} m must be 0.6–2.5 m")
    for w in f.windows:
        room = rooms.get(w.room.strip())
        if room is None:
            issues.append(f"{tag} window references unknown room '{w.room}'")
            continue
        if not 0.4 <= w.width <= 3.0 or not 0.4 <= w.height <= 2.4:
            issues.append(f"{tag} window in '{w.room}' must be 0.4–3.0 m wide and 0.4–2.4 m high")
        if not _touches_side(room, f, w.wall_side):
            issues.append(f"{tag} window in '{w.room}' is on the {w.wall_side} side but the room has no exterior wall there")
        elif w.width > (room.width if w.wall_side in ("north", "south") else room.depth) - 0.4:
            issues.append(f"{tag} window in '{w.room}' is wider than its wall allows")
    return issues


def _floor_issues(f: FloorPlan, tag: str) -> list[str]:
    issues: list[str] = []
    if not (MIN_FOOTPRINT <= f.footprint_width <= MAX_FOOTPRINT and MIN_FOOTPRINT <= f.footprint_depth <= MAX_FOOTPRINT):
        issues.append(f"{tag}: footprint sides must be {MIN_FOOTPRINT}–{MAX_FOOTPRINT} m")
    if not MIN_HEIGHT <= f.height <= MAX_HEIGHT:
        issues.append(f"{tag}: floor height must be {MIN_HEIGHT}–{MAX_HEIGHT} m")
    return issues + _room_issues(f, tag) + _opening_issues(f, tag)


def indoor_area(c: Concept) -> float:
    return sum(r.width * r.depth for f in c.floors for r in f.rooms if r.kind not in OUTDOOR)


def concept_issues(c: Concept, hints: ArchitectHints) -> list[str]:
    """All problems of one concept (empty list = valid)."""
    issues: list[str] = []
    levels = sorted(f.level for f in c.floors)
    if not c.floors or len(c.floors) > 3:
        issues.append("a concept must have 1–3 floors")
    elif levels != list(range(len(levels))):
        issues.append("floor levels must be 0, 1, 2 without gaps")
    if hints.floors is not None and len(c.floors) != hints.floors:
        issues.append(f"the user asked for {hints.floors} floor(s), concept has {len(c.floors)}")
    for f in c.floors:
        issues += _floor_issues(f, f"floor {f.level}")
    if hints.area_m2 is not None and c.floors:
        area = indoor_area(c)
        if abs(area - hints.area_m2) > AREA_TOLERANCE * hints.area_m2:
            issues.append(f"total indoor room area is {area:.0f} m² but the user asked for about {hints.area_m2:.0f} m²")
    if not 0 <= c.roof_pitch_deg <= 60 or (c.roof_type == "flat" and c.roof_pitch_deg > 5):
        issues.append("roof pitch must be 0–60° (0–5° for a flat roof)")
    if any(not HEX.match(p.hex) for p in c.palette):
        issues.append("palette colors must be #RRGGBB hex")
    if not c.materials:
        issues.append("materials list must not be empty")
    return issues


def snap_concept(c: Concept) -> Concept:
    """Rounds room coordinates to 5 cm so shared walls coincide exactly in the client conversion."""
    def snap(v: float) -> float:
        return round(round(v / EPS) * EPS, 2)

    floors = [
        f.model_copy(update={"rooms": [r.model_copy(update={k: snap(getattr(r, k)) for k in ("x", "y", "width", "depth")}) for r in f.rooms]})
        for f in c.floors
    ]
    return c.model_copy(update={"floors": floors})
