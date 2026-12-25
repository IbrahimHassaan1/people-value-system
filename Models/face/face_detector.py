"""
models/face/face_detector.py
Multi-model face detection pipeline.

Three backends are tried in priority order:
  1. YOLOv8-face    — best accuracy (requires ultralytics + yolov8n-face.pt)
  2. OpenCV DNN     — built-in res10_300x300 SSD (no extra weights needed)
  3. MediaPipe Face — lightweight CPU fallback

Each backend returns a list of FaceDetection objects that carry:
  - bbox (x1,y1,x2,y2) relative to the FULL frame
  - confidence
  - landmarks (dict of named keypoints, if available)
  - embedding placeholder (filled by FaceEmbedder later)
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from Utils.logger import get_logger

log = get_logger("face_detector")

BBox = Tuple[int, int, int, int]
Landmarks = Dict[str, Tuple[int, int]]   # e.g. {"left_eye": (x,y), ...}


@dataclass
class FaceDetection:
    """One detected face in a frame."""
    bbox: BBox                    # (x1, y1, x2, y2) in full-frame pixels
    confidence: float
    landmarks: Landmarks = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None   # set by FaceEmbedder

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    def crop(self, frame: np.ndarray, pad: int = 10) -> np.ndarray:
        """Return a padded crop of this face from *frame*."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.bbox
        x1 = max(0, x1 - pad);  y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad);  y2 = min(h, y2 + pad)
        return frame[y1:y2, x1:x2]


# ---------------------------------------------------------------------------
# Backend 1: YOLOv8-face
# ---------------------------------------------------------------------------

class _YOLOFaceBackend:
    NAME = "yolov8-face"

    def __init__(self):
        from ultralytics import YOLO
        weights = os.environ.get("YOLO_FACE_WEIGHTS", "yolov8n-face.pt")
        self._model = YOLO(weights)
        log.info(f"YOLOv8-face loaded: {weights}")

    def detect(self, frame: np.ndarray, conf: float) -> List[FaceDetection]:
        results = self._model.predict(frame, conf=conf, verbose=False)
        faces: List[FaceDetection] = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                c = float(box.conf[0].cpu().numpy())
                lm: Landmarks = {}
                # YOLOv8-face keypoints (5 pts: l_eye, r_eye, nose, l_mouth, r_mouth)
                if hasattr(r, "keypoints") and r.keypoints is not None:
                    kpts = r.keypoints.xy[0].cpu().numpy()
                    names = ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"]
                    for i, name in enumerate(names):
                        if i < len(kpts):
                            lm[name] = (int(kpts[i][0]), int(kpts[i][1]))
                faces.append(FaceDetection(bbox=(x1, y1, x2, y2), confidence=c, landmarks=lm))
        return faces


# ---------------------------------------------------------------------------
# Backend 2: OpenCV DNN (res10_300x300 Caffe SSD)
# ---------------------------------------------------------------------------

class _OpenCVDNNBackend:
    NAME = "opencv-dnn"
    _PROTO = "deploy.prototxt"
    _MODEL = "res10_300x300_ssd_iter_140000.caffemodel"

    def __init__(self):
        # Download weights if not present
        self._net = self._load_net()
        log.info("OpenCV DNN face detector loaded")

    def _load_net(self):
        import urllib.request
        base = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/"
        for fname, url_suffix in [(self._PROTO, self._PROTO), (self._MODEL, self._MODEL)]:
            if not os.path.exists(fname):
                try:
                    log.info(f"Downloading {fname} …")
                    urllib.request.urlretrieve(base + url_suffix, fname)
                except Exception as e:
                    log.warning(f"Could not download {fname}: {e}")
        if os.path.exists(self._PROTO) and os.path.exists(self._MODEL):
            return cv2.dnn.readNetFromCaffe(self._PROTO, self._MODEL)
        return None

    def detect(self, frame: np.ndarray, conf: float) -> List[FaceDetection]:
        if self._net is None:
            return []
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )
        self._net.setInput(blob)
        detections = self._net.forward()
        faces: List[FaceDetection] = []
        for i in range(detections.shape[2]):
            c = float(detections[0, 0, i, 2])
            if c < conf:
                continue
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            faces.append(FaceDetection(bbox=(x1, y1, x2, y2), confidence=c))
        return faces


# ---------------------------------------------------------------------------
# Backend 3: MediaPipe Face Detection
# ---------------------------------------------------------------------------

class _MediaPipeBackend:
    NAME = "mediapipe"

    def __init__(self):
        import mediapipe as mp
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1,  # 1 = full-range model (up to 5m)
            min_detection_confidence=0.5,
        )
        log.info("MediaPipe face detection loaded")

    def detect(self, frame: np.ndarray, conf: float) -> List[FaceDetection]:
        import mediapipe as mp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)
        faces: List[FaceDetection] = []
        if not results.detections:
            return faces
        h, w = frame.shape[:2]
        for det in results.detections:
            sc = det.score[0]
            if sc < conf:
                continue
            bb = det.location_data.relative_bounding_box
            x1 = int(bb.xmin * w);  y1 = int(bb.ymin * h)
            x2 = int((bb.xmin + bb.width) * w)
            y2 = int((bb.ymin + bb.height) * h)
            # 6 keypoints from MediaPipe
            lm: Landmarks = {}
            kp_names = ["right_eye","left_eye","nose","mouth","right_ear","left_ear"]
            for i, kp in enumerate(det.location_data.relative_keypoints):
                if i < len(kp_names):
                    lm[kp_names[i]] = (int(kp.x * w), int(kp.y * h))
            faces.append(FaceDetection(
                bbox=(max(0,x1), max(0,y1), min(w,x2), min(h,y2)),
                confidence=float(sc),
                landmarks=lm,
            ))
        return faces


# ---------------------------------------------------------------------------
# Public detector — tries backends in priority order
# ---------------------------------------------------------------------------

class FaceDetector:
    """
    Unified face detector that automatically selects the best available backend.

    Priority: YOLOv8-face → OpenCV DNN → MediaPipe

    Usage::

        detector = FaceDetector(conf=0.5)
        faces = detector.detect(frame)   # List[FaceDetection]
    """

    def __init__(self, conf: float = 0.5):
        self._conf    = conf
        self._backend = self._init_backend()

    def _init_backend(self):
        for BackendClass in [_YOLOFaceBackend, _OpenCVDNNBackend, _MediaPipeBackend]:
            try:
                b = BackendClass()
                log.info(f"Face detection backend: {BackendClass.NAME}")
                return b
            except Exception as e:
                log.warning(f"{BackendClass.NAME} unavailable: {e}")
        raise RuntimeError("No face detection backend available")

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        return self._backend.detect(frame, self._conf)

    @property
    def backend_name(self) -> str:
        return getattr(self._backend, "NAME", "unknown")
