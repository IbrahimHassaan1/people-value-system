"""
Models/tracking/tracker.py
Wraps deep-sort-realtime to maintain persistent person identities across frames.
Converts raw YOLO detections into confirmed Track objects.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from Utils.config_loader import config
from Utils.logger import get_logger

log = get_logger("tracker")


@dataclass
class Track:
    """A confirmed, active person track."""
    track_id: int
    bbox: tuple          # (x1, y1, x2, y2)
    confidence: float
    is_confirmed: bool = True


class DeepSORTTracker:
    """DeepSORT-based multi-object tracker.

    Usage::

        tracker = DeepSORTTracker()
        tracks  = tracker.update(detections, frame)

    *detections* is a list of ``Detection`` objects from ``YOLOModel.detect()``.
    *frame* is the BGR numpy array (required for appearance feature extraction).
    Returns a list of confirmed ``Track`` objects.
    """

    def __init__(self):
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError as exc:
            raise ImportError(
                "deep-sort-realtime is not installed.  "
                "Run: pip install deep-sort-realtime"
            ) from exc

        cfg = config.tracking
        self._tracker = DeepSort(
            max_age=cfg.max_age,
            n_init=cfg.n_init,
            max_cosine_distance=cfg.max_cosine_distance,
            nn_budget=cfg.nn_budget,
        )
        log.info("DeepSORT tracker initialised")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, detections, frame: np.ndarray) -> List[Track]:
        """Update tracker state with new detections and return active tracks.

        Parameters
        ----------
        detections:
            List of ``Detection`` from YOLOModel.
        frame:
            Current BGR frame (used for re-ID feature extraction).

        Returns
        -------
        List of ``Track`` objects for every *confirmed* track.
        """
        # DeepSort expects [[x1, y1, w, h], confidence, class_id]
        raw: list = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            w, h = x2 - x1, y2 - y1
            raw.append(([x1, y1, w, h], det.confidence, det.class_id))

        ds_tracks = self._tracker.update_tracks(raw, frame=frame)

        tracks: List[Track] = []
        for t in ds_tracks:
            if not t.is_confirmed():
                continue
            ltrb = t.to_ltrb()          # (x1, y1, x2, y2)
            x1, y1, x2, y2 = [int(v) for v in ltrb]
            tracks.append(Track(
                track_id=int(t.track_id),
                bbox=(x1, y1, x2, y2),
                confidence=t.det_conf or 1.0,
                is_confirmed=True,
            ))

        return tracks

    def reset(self) -> None:
        """Clear all internal tracker state (call between video files)."""
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError:
            return
        cfg = config.tracking
        self._tracker = DeepSort(
            max_age=cfg.max_age,
            n_init=cfg.n_init,
            max_cosine_distance=cfg.max_cosine_distance,
            nn_budget=cfg.nn_budget,
        )
        log.debug("Tracker state reset")