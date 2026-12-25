"""
Utils/helpers.py
Shared utility functions: geometry helpers, time formatters, zone lookup.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

BBox = Tuple[int, int, int, int]   # (x1, y1, x2, y2)


def bbox_center(bbox: BBox) -> Tuple[int, int]:
    """Return the (cx, cy) centre of a bounding box."""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) // 2, (y1 + y2) // 2


def iou(box_a: BBox, box_b: BBox) -> float:
    """Intersection-over-Union between two axis-aligned boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])

    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter)


def point_in_box(point: Tuple[int, int], box: BBox) -> bool:
    """Return True if *point* lies inside *box* (inclusive)."""
    px, py = point
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2


# ---------------------------------------------------------------------------
# Zone lookup
# ---------------------------------------------------------------------------

ZoneMap = Dict[str, BBox]


def resolve_zone(center: Tuple[int, int], zone_map: ZoneMap) -> str:
    """Return the name of the first zone that contains *center*, else 'unknown'."""
    for name, box in zone_map.items():
        if point_in_box(center, box):
            return name
    return "unknown"


def build_zone_map(zones_cfg) -> ZoneMap:
    """Convert the YAML zones namespace into a plain dict of BBoxes."""
    result: ZoneMap = {}
    for name, coords in vars(zones_cfg).items():
        if isinstance(coords, list) and len(coords) == 4:
            result[name] = tuple(coords)
    return result


# ---------------------------------------------------------------------------
# Time formatting
# ---------------------------------------------------------------------------

def format_duration(seconds: float) -> str:
    """Return a human-readable string like '2m 34s' or '45s'."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


# ---------------------------------------------------------------------------
# Colour ramp for heatmaps / overlays
# ---------------------------------------------------------------------------

def score_to_colour(score: float) -> Tuple[int, int, int]:
    """Map a value score [0-100] to an (R,G,B) tuple for overlay drawing.

    0   → blue  (0,   0, 255)
    50  → green (0, 255,   0)
    100 → red   (255,  0,   0)
    """
    score = max(0.0, min(100.0, score))
    t = score / 100.0
    if t < 0.5:
        k = t * 2
        return (0, int(255 * k), int(255 * (1 - k)))
    else:
        k = (t - 0.5) * 2
        return (int(255 * k), int(255 * (1 - k)), 0)