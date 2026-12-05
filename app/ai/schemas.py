"""Request/response models for /api/ai. The Concept models double as the JSON schema sent to Claude.

Concept models intentionally carry NO numeric constraints (structured outputs do not support
minimum/maximum); geometry and ranges are checked in layout.py instead.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Lang = Literal["uz", "ru", "en"]
RoomKind = Literal[
    "living", "bedroom", "kitchen", "dining", "bathroom", "toilet", "hall", "corridor",
    "office", "kids", "guest", "storage", "laundry", "garage", "balcony", "terrace", "other",
]
RoofType = Literal["flat", "gable", "hip", "shed", "mansard"]
WallSide = Literal["north", "south", "east", "west"]
MaterialCategory = Literal["walls", "roof", "facade", "floors", "ceilings", "insulation", "foundation", "windows_doors", "finishing"]
HouseStyle = Literal["modern", "minimalist", "classic", "national", "scandinavian", "hitech"]
RemontStyle = Literal["modern", "minimalism", "classic", "loft", "scandinavian", "national", "economy", "luxury"]

MAX_DESCRIPTION = 2000
MAX_NOTES = 500


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- architect request


class ArchitectHints(_Strict):
    area_m2: float | None = Field(default=None, gt=20, le=2000)
    floors: int | None = Field(default=None, ge=1, le=3)
    rooms: int | None = Field(default=None, ge=1, le=20)
    style: HouseStyle | None = None
    garage: bool | None = None
    balcony: bool | None = None
    budget_uzs: float | None = Field(default=None, gt=0, le=1e13)


class ArchitectRequest(_Strict):
    description: str = Field(min_length=10, max_length=MAX_DESCRIPTION)
    language: Lang = "uz"
    hints: ArchitectHints = Field(default_factory=ArchitectHints)
    variants: int = Field(default=3, ge=2, le=3)


# ---------------------------------------------------------------- concept (Claude output)


class RoomRect(_Strict):
    name: str
    kind: RoomKind
    x: float
    y: float
    width: float
    depth: float


class Door(_Strict):
    from_room: str
    to_room: str
    width: float


class Window(_Strict):
    room: str
    wall_side: WallSide
    width: float
    height: float


class FloorPlan(_Strict):
    level: int
    height: float
    footprint_width: float
    footprint_depth: float
    rooms: list[RoomRect]
    doors: list[Door]
    windows: list[Window]


class PaletteColor(_Strict):
    name: str
    hex: str
    usage: str


class MaterialItem(_Strict):
    name: str
    category: MaterialCategory
    note: str


class Concept(_Strict):
    title: str
    summary: str
    exterior_style: str
    exterior_description: str
    roof_type: RoofType
    roof_pitch_deg: float
    palette: list[PaletteColor]
    interior_notes: list[str]
    materials: list[MaterialItem]
    has_garage: bool
    has_balcony: bool
    floors: list[FloorPlan]


class ConceptSet(_Strict):
    concepts: list[Concept]


class ArchitectResponse(BaseModel):
    concepts: list[Concept]
    model: str
    repaired: bool


# ---------------------------------------------------------------- remont


class RemontVariant(BaseModel):
    mime: str
    data_base64: str


class RemontResponse(BaseModel):
    variants: list[RemontVariant]
    provider: str
    style: RemontStyle


def _strip_titles(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title" or not isinstance(v, str)}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def concept_set_schema() -> dict[str, Any]:
    """JSON schema for structured outputs (all objects additionalProperties:false, no numeric constraints)."""
    return _strip_titles(ConceptSet.model_json_schema())
