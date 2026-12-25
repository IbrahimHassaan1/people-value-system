"""
models/face/face_embedder.py
Extracts 128-d or 512-d face embeddings used for re-identification.

Two CNN backends:
  1. FaceNet (InceptionResNetV1 via facenet-pytorch)  — 512-d, very accurate
  2. LightCNN (custom lightweight 4-layer CNN built in PyTorch) — 128-d, fast

Both produce L2-normalised embeddings so cosine similarity == dot product.
"""
from __future__ import annotations
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

from Models.face.face_detector import FaceDetection
from Utils.logger import get_logger

log = get_logger("face_embedder")


# ---------------------------------------------------------------------------
# Backend 1: FaceNet via facenet-pytorch
# ---------------------------------------------------------------------------

class _FaceNetBackend:
    DIM = 512
    NAME = "facenet"

    def __init__(self, device: str = "cpu"):
        from facenet_pytorch import InceptionResnetV1
        self._model = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        self._device = device
        log.info("FaceNet (InceptionResNetV1/vggface2) loaded")

    def embed(self, face_crops: List[np.ndarray]) -> np.ndarray:
        """Return (N, 512) float32 embeddings for a list of BGR crops."""
        tensors = []
        for crop in face_crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            img = cv2.resize(rgb, (160, 160)).astype(np.float32) / 255.0
            t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
            tensors.append(t)
        batch = torch.cat(tensors, dim=0).to(self._device)
        with torch.no_grad():
            embs = self._model(batch)            # (N, 512)
            embs = F.normalize(embs, p=2, dim=1)
        return embs.cpu().numpy()


# ---------------------------------------------------------------------------
# Backend 2: LightCNN (custom, always available)
# ---------------------------------------------------------------------------

class _LightCNNModel(nn.Module):
    """Lightweight 4-block CNN for fast face embeddings (128-d)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                        # 56
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                        # 28
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                        # 14
            # Block 4
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),                              # 4×4
        )
        self.embed = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.embed(x)
        return F.normalize(x, p=2, dim=1)


class _LightCNNBackend:
    DIM = 128
    NAME = "lightcnn"

    def __init__(self, device: str = "cpu"):
        self._device = device
        self._model = _LightCNNModel().eval().to(device)
        log.info("LightCNN (128-d) face embedder ready (untrained — use for structure demo)")

    def embed(self, face_crops: List[np.ndarray]) -> np.ndarray:
        tensors = []
        for crop in face_crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            img = cv2.resize(rgb, (112, 112)).astype(np.float32) / 255.0
            t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
            tensors.append(t)
        batch = torch.cat(tensors, dim=0).to(self._device)
        with torch.no_grad():
            embs = self._model(batch)
        return embs.cpu().numpy()


# ---------------------------------------------------------------------------
# Public embedder
# ---------------------------------------------------------------------------

class FaceEmbedder:
    """
    Extracts L2-normalised embeddings for detected face crops.

    Tries FaceNet first; falls back to LightCNN (always available).

    Usage::

        embedder = FaceEmbedder()
        embedder.embed_detections(faces, frame)  # modifies face.embedding in-place
    """

    def __init__(self, device: str = "cpu"):
        self._backend = self._init_backend(device)

    def _init_backend(self, device: str):
        for cls in [_FaceNetBackend, _LightCNNBackend]:
            try:
                return cls(device)
            except Exception as e:
                log.warning(f"{cls.NAME} unavailable: {e}")
        raise RuntimeError("No face embedding backend available")

    def embed_detections(
        self,
        faces: List[FaceDetection],
        frame: np.ndarray,
    ) -> None:
        """Fill ``face.embedding`` in-place for every detection with a valid crop."""
        valid = [(i, f) for i, f in enumerate(faces) if f.area > 400]
        if not valid:
            return
        crops = [f.crop(frame) for _, f in valid]
        try:
            embs = self._backend.embed(crops)
            for (i, face), emb in zip(valid, embs):
                face.embedding = emb
        except Exception as e:
            log.error(f"Embedding error: {e}")

    def embed_crop(self, crop: np.ndarray) -> Optional[np.ndarray]:
        """Embed a single BGR face crop and return the embedding vector."""
        try:
            return self._backend.embed([crop])[0]
        except Exception as e:
            log.error(f"Single-crop embed error: {e}")
            return None

    @property
    def dim(self) -> int:
        return self._backend.DIM
