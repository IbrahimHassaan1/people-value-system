"""
pipeline/detector.py
Pipeline stage that supports YOLO, CNN, or Hybrid detection models.
"""

from __future__ import annotations
from typing import List

import numpy as np

from Utils.config_loader import config
from Utils.logger import get_logger
from Models.detection.yolo_model import YOLOModel, Detection

log = get_logger("pipeline.detector")


class Detector:
    """Flexible detection stage supporting multiple backends."""

    def __init__(self):
        mode = config.detection.mode

        log.info(f"Initializing detector with mode: {mode}")

        if mode == "yolo":
            from Models.detection.yolo_model import YOLOModel, Detection
            self._model = YOLOModel()

        elif mode == "cnn":
            from Models.detection.cnn_model import PersonValueCNN, Detection
            self._model = PersonValueCNN()

        elif mode == "hybrid":
            from Models.detection.hybrid_model import HybridPersonValueModel, Detection
            self._model = HybridPersonValueModel()

        else:
            raise ValueError(f"Unsupported detection mode: {mode}")

        # Save Detection class for typing consistency
        self._Detection = Detection

        log.info("Detector stage ready")

    # --------------------------------------------------

    def run(self, frame: np.ndarray) -> List:
        """Detect people in frame."""
        detections = self._model.detect(frame)

        if detections:
            log.debug(f"Detected {len(detections)} person(s)")

        return detections

    # --------------------------------------------------

    def warmup(self, frame: np.ndarray | None = None):
        """Optional warmup for model."""
        if hasattr(self._model, "warmup"):
            self._model.warmup(frame)
            log.debug("Detector warmup complete")