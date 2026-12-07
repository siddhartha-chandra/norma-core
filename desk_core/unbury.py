"""Select what to uncover using current mock observations and desk memory."""
from __future__ import annotations

import math

from .sightings import Sighting
from .station_bridge import MOCK_COVER_HEIGHT_FRACTION

MAX_COVERS = 2
POSITION_TOL_M = 0.01


def select_cover(
    target: Sighting, history: list[Sighting], visible: dict, table_z: float, *,
    target_radius_m: float, target_height_m: float,
) -> str | None:
    """Choose an exposed, later-seen item still occupying the remembered spot."""
    target_base_z = round(target.z - table_z, 4) if target.z is not None else 0.0
    min_cover_z = target_base_z + target_height_m * MOCK_COVER_HEIGHT_FRACTION
    latest = {}
    for sighting in history:  # newest first
        latest.setdefault(sighting.label.casefold(), sighting)
    for name, obj in visible.items():
        item = latest.get(name.casefold())
        if item is None or item.time <= target.time or name.casefold() == target.label.casefold():
            continue
        if obj["shape"] == "tray" or math.hypot(obj["x"] - item.x, obj["y"] - item.y) > POSITION_TOL_M:
            continue
        z = table_z + obj["z"]
        if item.z is not None and abs(z - item.z) > POSITION_TOL_M:
            continue
        if obj["z"] < min_cover_z:
            continue
        if math.hypot(item.x - target.x, item.y - target.y) < obj["radius_m"] + target_radius_m:
            return name
    return None
