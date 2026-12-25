"""
tests/test_detector.py
Unit tests for the Detector pipeline stage.
YOLOModel is mocked so tests run without GPU or model weights.
"""
from __future__ import annotations
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from Models.detection.yolo_model import Detection



@pytest.fixture
def dummy_frame():
    return np.zeros((720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def mock_detections():
    return [
        Detection(bbox=(100, 200, 300, 500), confidence=0.92),
        Detection(bbox=(700, 150, 900, 600), confidence=0.78),
    ]


def test_detection_dataclass():
    det = Detection(bbox=(10, 20, 100, 200), confidence=0.9)
    assert det.bbox == (10, 20, 100, 200)
    assert det.confidence == pytest.approx(0.9)
    assert det.class_id == 0


def test_detector_run_returns_list(dummy_frame, mock_detections):
    """Detector.run() should return whatever YOLOModel.detect() returns."""
    with patch("pipeline.detector.YOLOModel") as MockYOLO:
        instance = MockYOLO.return_value
        instance.detect.return_value = mock_detections

        from pipeline.detector import Detector
        d = Detector()
        result = d.run(dummy_frame)

    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0].confidence == pytest.approx(0.92)


def test_detector_empty_frame(dummy_frame):
    """Detector should return an empty list when no people are found."""
    with patch("pipeline.detector.YOLOModel") as MockYOLO:
        instance = MockYOLO.return_value
        instance.detect.return_value = []

        from pipeline.detector import Detector
        d = Detector()
        result = d.run(dummy_frame)

    assert result == []