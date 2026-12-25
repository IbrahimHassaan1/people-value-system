"""
models/cnn/feature_extractor.py
Multi-scale CNN appearance feature extractor.

Combines features from three scales to build a robust appearance
descriptor used for both Re-ID and value scoring:

  Scale 1 (fine)   : 32×32 patch   →  64-d  local texture
  Scale 2 (mid)    : 64×64 patch   → 128-d  structural
  Scale 3 (coarse) : 128×128 patch → 256-d  global appearance
                                       ───
                                       448-d  final descriptor

The descriptor is L2-normalised before returning.
"""
from __future__ import annotations
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

from Utils.logger import get_logger

log = get_logger("cnn_features")


# ---------------------------------------------------------------------------
# Scale-specific CNN branches
# ---------------------------------------------------------------------------

def _make_branch(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(64 * 16, out_c),
        nn.ReLU(inplace=True),
    )


class MultiScaleCNN(nn.Module):
    """
    Three-branch multi-scale feature extractor.

    Each branch independently processes a different resolution crop and
    produces a partial descriptor; the three are concatenated.
    """

    SIZES = [(32, 32), (64, 64), (128, 128)]
    DIMS  = [64, 128, 256]

    def __init__(self):
        super().__init__()
        self.branch1 = _make_branch(3, self.DIMS[0])
        self.branch2 = _make_branch(3, self.DIMS[1])
        self.branch3 = _make_branch(3, self.DIMS[2])
        self.total_dim = sum(self.DIMS)   # 448

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor) -> torch.Tensor:
        f1 = self.branch1(x1)
        f2 = self.branch2(x2)
        f3 = self.branch3(x3)
        out = torch.cat([f1, f2, f3], dim=1)
        return F.normalize(out, p=2, dim=1)


# ---------------------------------------------------------------------------
# Public extractor
# ---------------------------------------------------------------------------

class CNNFeatureExtractor:
    """
    Extracts multi-scale appearance descriptors from person body crops.

    Usage::

        extractor = CNNFeatureExtractor()
        descriptor = extractor.extract(body_crop)   # np.ndarray (448,)
        batch_desc = extractor.extract_batch(crops)  # np.ndarray (N, 448)
    """

    def __init__(self, device: str = "cpu"):
        self._device = device
        self._model  = MultiScaleCNN().eval().to(device)
        self.dim     = self._model.total_dim
        log.info(f"MultiScaleCNN feature extractor ready — output dim: {self.dim}")

    def extract(self, crop: np.ndarray) -> np.ndarray:
        return self.extract_batch([crop])[0]

    def extract_batch(self, crops: List[np.ndarray]) -> np.ndarray:
        """Return (N, 448) float32 descriptors for a list of BGR body crops."""
        scales = [[], [], []]
        for crop in crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            for s, (h, w) in enumerate(MultiScaleCNN.SIZES):
                resized = cv2.resize(rgb, (w, h)).astype(np.float32) / 255.0
                t = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
                scales[s].append(t)

        batches = [torch.cat(s, dim=0).to(self._device) for s in scales]
        with torch.no_grad():
            out = self._model(*batches)
        return out.cpu().numpy()

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two L2-normalised descriptors."""
        return float(np.dot(a, b))
