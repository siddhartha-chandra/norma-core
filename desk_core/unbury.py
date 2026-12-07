"""Select what to uncover using current mock observations and desk memory."""
from __future__ import annotations

import math

from .sightings import Sighting

MAX_COVERS = 2
POSITION_TOL_M = 0.01


def select_cover(
    target: Sighting, history: list[Sighting], visible: dict, table_z: float, target_radius_m: float,
) -> str | None:
    """Choose an exposed, later-seen item still occupying the remembered spot."""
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
        if target.z is not None and z <= target.z:
            continue
        if math.hypot(item.x - target.x, item.y - target.y) < obj["radius_m"] + target_radius_m:
            return name
    return None
