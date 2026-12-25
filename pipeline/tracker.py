"""
pipeline/tracker.py
Pipeline stage that wraps DeepSORTTracker.
Converts detections to confirmed tracks for downstream stages.
"""
from __future__ import annotations
from typing import List

import numpy as np

from Models.tracking.tracker import DeepSORTTracker, Track
from Models.detection.yolo_model import Detection
from Utils.logger import get_logger

log = get_logger("pipeline.tracker")


class TrackerStage:
    """Pipeline stage wrapping DeepSORT."""

    def __init__(self):
        self._tracker = DeepSORTTracker()
        log.info("Tracker stage ready")

    def run(self, detections: List[Detection], frame: np.ndarray) -> List[Track]:
        tracks = self._tracker.update(detections, frame)
        log.debug(f"{len(tracks)} active track(s)")
        return tracks

    def reset(self) -> None:
        self._tracker.reset()