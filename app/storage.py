"""Storage directory handling. All feature data lives under settings.storage_path/<area>/."""

import re
from pathlib import Path

from .config import get_settings

AREAS = ("scan", "ai", "masters", "tmp")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def ensure_storage() -> Path:
    root = get_settings().storage_path
    for area in AREAS:
        (root / area).mkdir(parents=True, exist_ok=True)
    return root


def area_dir(area: str) -> Path:
    if area not in AREAS:
        raise ValueError(f"unknown storage area: {area}")
    path = get_settings().storage_path / area
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_child(area: str, item_id: str) -> Path:
    """Path for an item id inside an area; rejects ids that could escape the directory."""
    if not _SAFE_ID.match(item_id):
        raise ValueError("invalid id")
    return area_dir(area) / item_id
