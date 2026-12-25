"""
Models/detection/yolo_model.py
Thin wrapper around an Ultralytics YOLO model that filters detections
to the 'person' class and exposes a simple list-of-dicts interface.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

import numpy as np

from Utils.config_loader import config
from Utils.logger import get_logger

log = get_logger("detector")


@dataclass
class Detection:
    """A single person detection in one frame."""
    bbox: tuple          # (x1, y1, x2, y2) in pixel coords
    confidence: float
    class_id: int = 0    # always 0 (person) in this system


class YOLOModel:
    """Wraps Ultralytics YOLO for real-time person detection.

    Usage::

        model = YOLOModel()
        detections = model.detect(frame)   # frame is a BGR np.ndarray

    The model weights are downloaded automatically on first instantiation
    if *model_path* does not exist locally.
    """

    def __init__(self):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed.  Run: pip install ultralytics"
            ) from exc

        cfg = config.detection
        self._model_path: str = cfg.model_path
        self._conf: float = cfg.confidence_threshold
        self._iou: float = cfg.iou_threshold
        self._device: str = cfg.device
        self._classes: list = list(cfg.classes)

        log.info(f"Loading YOLO model from '{self._model_path}' on {self._device}")
        self._model = YOLO(self._model_path)
        log.info("YOLO model ready")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run inference on *frame* and return a list of person detections."""
        results = self._model.predict(
            frame,
            conf=self._conf,
            iou=self._iou,
            device=self._device,
            classes=self._classes,
            verbose=False,
        )
        detections: List[Detection] = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                cls  = int(box.cls[0].cpu().numpy())
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls,
                ))
        return detections

    def warmup(self, frame: np.ndarray | None = None) -> None:
        """Optional warm-up pass so the first real frame is not slow."""
        dummy = frame if frame is not None else np.zeros((640, 640, 3), dtype=np.uint8)
        self.detect(dummy)
        log.debug("YOLO warmup complete")
