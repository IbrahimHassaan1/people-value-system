"""
models/movement/pattern_recognizer.py
Movement pattern recognition using a CNN + LSTM hybrid architecture.

The CNN encodes spatial position/velocity features per frame.
The LSTM captures temporal sequences of movement to classify patterns.

Recognised patterns:
  - BROWSING       Slow, non-linear wandering (high-value)
  - PURPOSEFUL     Directed fast movement toward a target
  - STATIONARY     Almost no movement
  - ERRATIC        Fast unpredictable direction changes
  - LINGERING      Slow drift around a small area (medium-value)
  - EXITING        Consistent movement toward the frame edge

Pattern is updated every WINDOW_SIZE frames (~1-2 seconds at 30fps).
"""
from __future__ import annotations
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from Utils.logger import get_logger

log = get_logger("movement_pattern")

WINDOW_SIZE  = 20   # frames of trajectory to classify
FEATURE_DIM  = 8    # per-frame feature vector size
NUM_CLASSES  = 6
MIN_FRAMES   = 5    # minimum frames before we classify


class MovementPattern(str, Enum):
    BROWSING    = "browsing"
    PURPOSEFUL  = "purposeful"
    STATIONARY  = "stationary"
    ERRATIC     = "erratic"
    LINGERING   = "lingering"
    EXITING     = "exiting"
    UNKNOWN     = "unknown"


# Pattern → value multiplier (used downstream by ValueModel)
PATTERN_VALUE_MULT: Dict[str, float] = {
    MovementPattern.BROWSING:   1.4,
    MovementPattern.LINGERING:  1.2,
    MovementPattern.STATIONARY: 1.0,
    MovementPattern.PURPOSEFUL: 0.8,
    MovementPattern.ERRATIC:    0.6,
    MovementPattern.EXITING:    0.3,
    MovementPattern.UNKNOWN:    1.0,
}


# ---------------------------------------------------------------------------
# CNN-LSTM classifier
# ---------------------------------------------------------------------------

class _MovementCNNLSTM(nn.Module):
    """
    Trajectory classifier.

    Input:  (batch, WINDOW_SIZE, FEATURE_DIM) trajectory tensor
    Output: (batch, NUM_CLASSES) logits

    Architecture:
      1. Per-timestep 1-D CNN to extract local motion patterns
      2. Bidirectional LSTM to capture temporal dependencies
      3. Attention pooling over LSTM outputs
      4. FC head → class logits
    """

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        hidden_dim:  int = 64,
        num_classes: int = NUM_CLASSES,
        num_layers:  int = 2,
    ):
        super().__init__()
        # 1-D temporal CNN (treats feature_dim as channels)
        self.cnn = nn.Sequential(
            nn.Conv1d(feature_dim, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_dim * 2   # bidirectional
        # Self-attention query
        self.attn = nn.Linear(lstm_out_dim, 1)
        # Classifier head
        self.head = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        cnn_in = x.permute(0, 2, 1)          # (B, F, T)
        cnn_out = self.cnn(cnn_in)             # (B, 64, T)
        lstm_in = cnn_out.permute(0, 2, 1)    # (B, T, 64)
        lstm_out, _ = self.lstm(lstm_in)       # (B, T, H*2)
        # Attention pooling
        weights = F.softmax(self.attn(lstm_out), dim=1)  # (B, T, 1)
        context = (lstm_out * weights).sum(dim=1)         # (B, H*2)
        return self.head(context)


# ---------------------------------------------------------------------------
# Per-track feature extractor
# ---------------------------------------------------------------------------

@dataclass
class _TrackHistory:
    """Maintains the raw position history for one track."""
    positions: Deque[Tuple[int, int]] = field(
        default_factory=lambda: deque(maxlen=WINDOW_SIZE + 5)
    )
    timestamps: Deque[float] = field(
        default_factory=lambda: deque(maxlen=WINDOW_SIZE + 5)
    )
    pattern: MovementPattern = MovementPattern.UNKNOWN
    confidence: float = 0.0

    def add(self, cx: int, cy: int, ts: float) -> None:
        self.positions.append((cx, cy))
        self.timestamps.append(ts)

    @property
    def ready(self) -> bool:
        return len(self.positions) >= MIN_FRAMES


def _extract_features(history: _TrackHistory, frame_w: int, frame_h: int) -> np.ndarray:
    """
    Compute an (N, FEATURE_DIM) feature matrix from position history.

    Features per step:
      0: norm_x           — x/frame_width  (0-1)
      1: norm_y           — y/frame_height (0-1)
      2: dx               — x displacement (norm)
      3: dy               — y displacement (norm)
      4: speed            — euclidean speed (norm)
      5: direction_sin    — sin of heading angle
      6: direction_cos    — cos of heading angle
      7: dist_to_edge     — min distance to any frame edge (norm)
    """
    pts = list(history.positions)
    N   = len(pts)
    feats = np.zeros((N, FEATURE_DIM), dtype=np.float32)

    for i, (x, y) in enumerate(pts):
        nx = x / max(frame_w, 1)
        ny = y / max(frame_h, 1)
        feats[i, 0] = nx
        feats[i, 1] = ny

        if i > 0:
            dx = (x - pts[i-1][0]) / max(frame_w, 1)
            dy = (y - pts[i-1][1]) / max(frame_h, 1)
            speed = math.hypot(dx, dy)
            angle = math.atan2(dy, dx)
            feats[i, 2] = dx
            feats[i, 3] = dy
            feats[i, 4] = speed
            feats[i, 5] = math.sin(angle)
            feats[i, 6] = math.cos(angle)

        # Distance to nearest edge (normalised)
        edge_dist = min(nx, ny, 1.0 - nx, 1.0 - ny)
        feats[i, 7] = edge_dist

    return feats


# ---------------------------------------------------------------------------
# Rule-based classifier (used when CNN hasn't been trained)
# ---------------------------------------------------------------------------

def _rule_classify(feats: np.ndarray) -> Tuple[MovementPattern, float]:
    """Heuristic classification from motion statistics."""
    speeds    = feats[1:, 4]           # velocity magnitudes
    edge_dist = feats[:, 7]
    dx_seq    = feats[1:, 2]
    dy_seq    = feats[1:, 3]

    mean_speed = float(speeds.mean()) if len(speeds) else 0.0
    max_speed  = float(speeds.max())  if len(speeds) else 0.0

    # Direction change = angle difference between consecutive steps
    dir_changes = 0
    for i in range(1, len(feats) - 1):
        a1 = math.atan2(feats[i,   3], feats[i,   2])
        a2 = math.atan2(feats[i+1, 3], feats[i+1, 2])
        diff = abs(math.atan2(math.sin(a2 - a1), math.cos(a2 - a1)))
        if diff > math.radians(45):
            dir_changes += 1

    near_edge = float(edge_dist.min()) < 0.08

    if mean_speed < 0.002:
        return MovementPattern.STATIONARY, 0.85
    if near_edge and mean_speed > 0.004:
        return MovementPattern.EXITING, 0.80
    if dir_changes > len(feats) * 0.4 and max_speed > 0.01:
        return MovementPattern.ERRATIC, 0.75
    if mean_speed < 0.005 and dir_changes < 3:
        return MovementPattern.LINGERING, 0.80
    if mean_speed > 0.008 and dir_changes < len(feats) * 0.2:
        return MovementPattern.PURPOSEFUL, 0.78
    return MovementPattern.BROWSING, 0.70


# ---------------------------------------------------------------------------
# Public recognizer
# ---------------------------------------------------------------------------

class PatternRecognizer:
    """
    Maintains per-track movement history and classifies movement patterns.

    Usage::

        recognizer = PatternRecognizer(frame_size=(1280, 720))
        recognizer.update(track_id=1, center=(640, 360), timestamp=time.time())
        pattern, conf = recognizer.get_pattern(track_id=1)
    """

    def __init__(self, frame_size: Tuple[int, int] = (1280, 720)):
        self._fw, self._fh = frame_size
        self._histories: Dict[int, _TrackHistory] = {}
        self._model = _MovementCNNLSTM().eval()
        self._use_nn = False   # True after supervised training
        log.info("PatternRecognizer ready (rule-based + CNN-LSTM architecture)")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        track_id: int,
        center: Tuple[int, int],
        timestamp: float,
    ) -> None:
        """Add a position observation for *track_id*."""
        if track_id not in self._histories:
            self._histories[track_id] = _TrackHistory()
        self._histories[track_id].add(center[0], center[1], timestamp)
        # Classify every 5 new observations
        if len(self._histories[track_id].positions) % 5 == 0:
            self._classify(track_id)

    def get_pattern(self, track_id: int) -> Tuple[MovementPattern, float]:
        """Return (pattern, confidence) for the given track."""
        hist = self._histories.get(track_id)
        if hist is None or not hist.ready:
            return MovementPattern.UNKNOWN, 0.0
        return hist.pattern, hist.confidence

    def get_value_multiplier(self, track_id: int) -> float:
        pattern, _ = self.get_pattern(track_id)
        return PATTERN_VALUE_MULT.get(pattern, 1.0)

    def get_trajectory(self, track_id: int) -> List[Tuple[int, int]]:
        hist = self._histories.get(track_id)
        return list(hist.positions) if hist else []

    def remove(self, track_id: int) -> None:
        self._histories.pop(track_id, None)

    def reset(self) -> None:
        self._histories.clear()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _classify(self, track_id: int) -> None:
        hist = self._histories[track_id]
        if not hist.ready:
            return
        feats = _extract_features(hist, self._fw, self._fh)
        if self._use_nn and len(feats) >= WINDOW_SIZE:
            pattern, conf = self._nn_classify(feats[-WINDOW_SIZE:])
        else:
            pattern, conf = _rule_classify(feats)
        hist.pattern    = pattern
        hist.confidence = conf

    def _nn_classify(self, feats: np.ndarray) -> Tuple[MovementPattern, float]:
        """Run the CNN-LSTM classifier on a fixed-length feature window."""
        t = torch.from_numpy(feats).unsqueeze(0)   # (1, T, F)
        with torch.no_grad():
            logits = self._model(t)                 # (1, C)
            probs  = F.softmax(logits, dim=1)[0]
        idx   = int(probs.argmax().item())
        conf  = float(probs[idx].item())
        classes = [
            MovementPattern.BROWSING,
            MovementPattern.PURPOSEFUL,
            MovementPattern.STATIONARY,
            MovementPattern.ERRATIC,
            MovementPattern.LINGERING,
            MovementPattern.EXITING,
        ]
        return classes[idx], conf

    def load_weights(self, path: str) -> None:
        """Load pre-trained CNN-LSTM weights."""
        state = torch.load(path, map_location="cpu")
        self._model.load_state_dict(state)
        self._model.eval()
        self._use_nn = True
        log.info(f"Pattern CNN-LSTM weights loaded from {path}")
