"""
visualization/draw_boxes.py
Full annotated overlay renderer — v2.

Per-person annotations:
  - Bounding box coloured by value score tier
  - Face box + landmarks (when detected)
  - Trajectory trail
  - Label: global_id, visit count, re-entry badge, dwell, zone, pattern
  - HUD: occupancy, avg dwell, avg score, fps, gallery size
"""
from __future__ import annotations
from typing import List

import cv2
import numpy as np

from pipeline.pipeline import FrameResult, PersonState
from Models.movement.pattern_recognizer import MovementPattern
from Utils.helpers import format_duration, score_to_colour

_FONT   = cv2.FONT_HERSHEY_SIMPLEX
_MONO   = cv2.FONT_HERSHEY_PLAIN

# Tier colours (BGR)
_TIER_COLOUR = {
    "high": (60, 200, 90),
    "mid":  (30, 170, 220),
    "low":  (120, 120, 120),
}
# Pattern icon chars
_PATTERN_ICON = {
    MovementPattern.BROWSING:   "~",
    MovementPattern.PURPOSEFUL: "→",
    MovementPattern.STATIONARY: "■",
    MovementPattern.ERRATIC:    "!",
    MovementPattern.LINGERING:  "◉",
    MovementPattern.EXITING:    "↗",
    MovementPattern.UNKNOWN:    "?",
}


def draw_frame(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    out = frame.copy()
    for person in result.people:
        _draw_trajectory(out, person)
        _draw_face(out, person)
        _draw_person_box(out, person)
    _draw_hud(out, result)
    return out


# ---------------------------------------------------------------------------
# Per-person
# ---------------------------------------------------------------------------

def _draw_trajectory(frame: np.ndarray, person: PersonState) -> None:
    pts = person.trajectory
    if len(pts) < 2:
        return
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        r, g, b = person.value.value_score / 100, alpha, 0.3
        colour  = (int(b*255), int(g*180), int(r*255))
        cv2.line(frame, pts[i-1], pts[i], colour, 1, cv2.LINE_AA)


def _draw_face(frame: np.ndarray, person: PersonState) -> None:
    if person.face is None:
        return
    fx1, fy1, fx2, fy2 = person.face.bbox
    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 220, 255), 1)
    for name, (kx, ky) in person.face.landmarks.items():
        cv2.circle(frame, (kx, ky), 2, (0, 220, 255), -1)


def _draw_person_box(frame: np.ndarray, person: PersonState) -> None:
    x1, y1, x2, y2 = person.bbox
    tier    = person.value.tier
    colour  = _TIER_COLOUR.get(tier, _TIER_COLOUR["low"])
    score   = person.value.value_score
    pattern = person.pattern
    icon    = _PATTERN_ICON.get(pattern, "?")

    # ── Box ───────────────────────────────────────────────────────────
    thickness = 2 if tier != "high" else 3
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)

    # ── Re-entry badge (top-right corner) ────────────────────────────
    if person.is_reentry or person.visit_count > 1:
        badge_txt = f"x{person.visit_count}"
        bx = x2 - 36;  by = y1 + 2
        cv2.rectangle(frame, (bx-2, by), (x2, by+16), (0, 80, 220), -1)
        cv2.putText(frame, badge_txt, (bx, by+12), _FONT, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # ── Label background ──────────────────────────────────────────────
    lines = [
        f"G#{person.global_id}  T#{person.track_id}  {score:.0f}pts",
        f"{format_duration(person.dwell_seconds)}  [{person.current_zone}]",
        f"{icon} {pattern.value}  ({person.pattern_conf*100:.0f}%)",
    ]
    lh = 16;  pad = 3
    box_h = lh * len(lines) + pad * 2
    cv2.rectangle(frame, (x1, y1 - box_h - 1), (x2, y1), colour, -1)
    for i, line in enumerate(lines):
        ty = y1 - box_h + pad + lh * i + 11
        cv2.putText(frame, line, (x1 + 3, ty), _FONT, 0.38,
                    (10, 10, 10), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# HUD overlay
# ---------------------------------------------------------------------------

def _draw_hud(frame: np.ndarray, result: FrameResult) -> None:
    lines = [
        f"Occupancy  : {result.occupancy}",
        f"Re-entries : {result.reentry_count}",
        f"Avg dwell  : {format_duration(result.avg_dwell)}",
        f"Avg score  : {result.avg_value:.1f}",
        f"FPS        : {result.fps}",
    ]
    lh, pad = 20, 8
    w = 240;  h = lh * len(lines) + pad * 2
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    for i, line in enumerate(lines):
        y = pad + lh * i + 14
        cv2.putText(frame, line, (pad, y), _FONT, 0.44,
                    (210, 210, 210), 1, cv2.LINE_AA)
