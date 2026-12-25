"""
models/reid/person_reid.py
Full-body person re-identification (Re-ID).

Uses OSNet (torchreid) for body appearance embeddings, combined with
face embeddings when available, to match people who leave and re-enter frame.

Architecture:
  ┌──────────────┐    ┌───────────────┐
  │ Body crop    │───▶│ OSNet CNN     │──▶ 512-d body emb
  └──────────────┘    └───────────────┘         │
  ┌──────────────┐    ┌───────────────┐          │  concat → 640-d
  │ Face crop    │───▶│ FaceEmbedder  │──▶ 128-d │  or 512-d body only
  └──────────────┘    └───────────────┘         │
                                           ┌─────▼──────┐
                                           │  Gallery   │
                                           │  cosine    │
                                           │  matching  │
                                           └────────────┘
"""
from __future__ import annotations
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

from Utils.logger import get_logger

log = get_logger("person_reid")

COSINE_THRESHOLD = 0.65   # below this distance = same person
MAX_GALLERY_AGE  = 300    # seconds before gallery entry expires
GALLERY_MAX_EMBS = 5      # keep this many embeddings per identity


# ---------------------------------------------------------------------------
# Lightweight OSNet-inspired body feature extractor
# (Self-contained; swap for torchreid if available)
# ---------------------------------------------------------------------------

class _DepthwiseSeparable(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x):
        return F.relu(self.bn2(self.pw(F.relu(self.bn1(self.dw(x))))), inplace=True)


class _OmniScaleBlock(nn.Module):
    """Omni-scale feature learning block (simplified single-scale)."""
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        mid = out_c // 4
        self.br1 = _DepthwiseSeparable(in_c, mid)
        self.br2 = nn.Sequential(_DepthwiseSeparable(in_c, mid), _DepthwiseSeparable(mid, mid))
        self.br3 = nn.Sequential(
            _DepthwiseSeparable(in_c, mid),
            _DepthwiseSeparable(mid, mid),
            _DepthwiseSeparable(mid, mid),
        )
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(in_c, 3), nn.Softmax(dim=1))
        self.proj = nn.Conv2d(mid, out_c, 1, bias=False)
        self.bn   = nn.BatchNorm2d(out_c)
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

    def forward(self, x):
        g  = self.gate(x)
        b1 = self.br1(x)
        b2 = self.br2(x)
        b3 = self.br3(x)
        out = g[:,0:1,None,None]*b1 + g[:,1:2,None,None]*b2 + g[:,2:3,None,None]*b3
        out = F.relu(self.bn(self.proj(out)) + self.skip(x), inplace=True)
        return out


class _MiniOSNet(nn.Module):
    """Compact OSNet-inspired Re-ID backbone → 512-d embedding."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, padding=1),
        )
        self.layer1 = _OmniScaleBlock(32, 64)
        self.pool1  = nn.MaxPool2d(2, 2)
        self.layer2 = _OmniScaleBlock(64, 128)
        self.pool2  = nn.MaxPool2d(2, 2)
        self.layer3 = _OmniScaleBlock(128, 256)
        self.global_avg = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Linear(256, 512)
        self.bn  = nn.BatchNorm1d(512)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = self.layer3(x)
        x = self.global_avg(x).flatten(1)
        x = self.bn(self.fc(x))
        return F.normalize(x, p=2, dim=1)


class _BodyEmbedder:
    DIM = 512

    def __init__(self, device: str = "cpu"):
        self._device = device
        # Try torchreid first
        try:
            import torchreid
            self._model = torchreid.models.build_model(
                name="osnet_x1_0", num_classes=1,
                pretrained=True, use_gpu=(device != "cpu"),
            )
            self._model.eval()
            self._use_torchreid = True
            log.info("Body Re-ID: torchreid OSNet-x1.0 (pretrained)")
        except Exception:
            self._model = _MiniOSNet().eval().to(device)
            self._use_torchreid = False
            log.info("Body Re-ID: mini-OSNet (lightweight fallback)")

    def embed(self, crops: List[np.ndarray]) -> np.ndarray:
        tensors = []
        for c in crops:
            rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            img = cv2.resize(rgb, (128, 256)).astype(np.float32) / 255.0
            img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            tensors.append(torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0))
        batch = torch.cat(tensors, dim=0).float().to(self._device)
        with torch.no_grad():
            embs = self._model(batch)
        return F.normalize(embs, p=2, dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# Gallery entry
# ---------------------------------------------------------------------------

@dataclass
class GalleryEntry:
    """Stored identity in the Re-ID gallery."""
    global_id: int
    embeddings: List[np.ndarray] = field(default_factory=list)
    face_embeddings: List[np.ndarray] = field(default_factory=list)
    last_seen: float = field(default_factory=time.time)
    visit_count: int = 1
    total_dwell: float = 0.0

    def mean_embedding(self) -> Optional[np.ndarray]:
        if not self.embeddings:
            return None
        stack = np.stack(self.embeddings, axis=0)
        m = stack.mean(axis=0)
        n = np.linalg.norm(m)
        return m / n if n > 1e-8 else m

    def mean_face_embedding(self) -> Optional[np.ndarray]:
        if not self.face_embeddings:
            return None
        stack = np.stack(self.face_embeddings, axis=0)
        m = stack.mean(axis=0)
        n = np.linalg.norm(m)
        return m / n if n > 1e-8 else m

    def add_embedding(self, emb: np.ndarray) -> None:
        self.embeddings.append(emb)
        if len(self.embeddings) > GALLERY_MAX_EMBS:
            self.embeddings.pop(0)

    def add_face_embedding(self, emb: np.ndarray) -> None:
        self.face_embeddings.append(emb)
        if len(self.face_embeddings) > GALLERY_MAX_EMBS:
            self.face_embeddings.pop(0)

    @property
    def is_expired(self) -> bool:
        return (time.time() - self.last_seen) > MAX_GALLERY_AGE


# ---------------------------------------------------------------------------
# ReID Manager
# ---------------------------------------------------------------------------

class PersonReID:
    """
    Maintains a gallery of known person identities.

    When a new track appears:
      - Embed its body crop (+ face crop if available)
      - Search the gallery for a match
      - If match found → it's a re-entry: reuse global_id, increment visit_count
      - If no match   → new person: assign a new global_id

    Usage::

        reid = PersonReID()
        global_id, is_reentry = reid.identify(track_id, body_crop, face_crop)
    """

    def __init__(self, device: str = "cpu"):
        self._body_embedder = _BodyEmbedder(device)
        self._gallery: Dict[int, GalleryEntry] = {}
        self._track_to_global: Dict[int, int] = {}
        self._next_global_id = 1
        log.info("PersonReID gallery initialised")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def identify(
        self,
        track_id: int,
        body_crop: np.ndarray,
        face_emb: Optional[np.ndarray] = None,
    ) -> Tuple[int, bool]:
        """Return (global_id, is_reentry).

        If *track_id* was already assigned a global_id this session,
        return it immediately.  Otherwise embed and match.
        """
        if track_id in self._track_to_global:
            gid = self._track_to_global[track_id]
            if gid in self._gallery:
                self._gallery[gid].last_seen = time.time()
                # Update gallery with fresh embedding
                try:
                    emb = self._body_embedder.embed([body_crop])[0]
                    self._gallery[gid].add_embedding(emb)
                    if face_emb is not None:
                        self._gallery[gid].add_face_embedding(face_emb)
                except Exception:
                    pass
            return gid, False

        # First time seeing this track_id — embed and search gallery
        try:
            body_emb = self._body_embedder.embed([body_crop])[0]
        except Exception as e:
            log.warning(f"Body embed failed for track {track_id}: {e}")
            return self._new_identity(track_id, None, face_emb)

        self._expire_gallery()
        match_gid, dist = self._search(body_emb, face_emb)

        if match_gid is not None:
            # Re-entry
            entry = self._gallery[match_gid]
            entry.add_embedding(body_emb)
            if face_emb is not None:
                entry.add_face_embedding(face_emb)
            entry.last_seen  = time.time()
            entry.visit_count += 1
            self._track_to_global[track_id] = match_gid
            log.info(f"Re-entry: track #{track_id} → global_id #{match_gid} "
                     f"(visit #{entry.visit_count}, dist={dist:.3f})")
            return match_gid, True
        else:
            return self._new_identity(track_id, body_emb, face_emb)

    def update_dwell(self, global_id: int, dwell_delta: float) -> None:
        if global_id in self._gallery:
            self._gallery[global_id].total_dwell += dwell_delta

    def get_entry(self, global_id: int) -> Optional[GalleryEntry]:
        return self._gallery.get(global_id)

    def get_visit_count(self, global_id: int) -> int:
        entry = self._gallery.get(global_id)
        return entry.visit_count if entry else 1

    def release_track(self, track_id: int) -> None:
        """Call when a track exits; detaches track-to-global mapping."""
        self._track_to_global.pop(track_id, None)

    @property
    def gallery_size(self) -> int:
        return len(self._gallery)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _new_identity(
        self,
        track_id: int,
        body_emb: Optional[np.ndarray],
        face_emb: Optional[np.ndarray],
    ) -> Tuple[int, bool]:
        gid = self._next_global_id
        self._next_global_id += 1
        entry = GalleryEntry(global_id=gid)
        if body_emb is not None:
            entry.add_embedding(body_emb)
        if face_emb is not None:
            entry.add_face_embedding(face_emb)
        self._gallery[gid] = entry
        self._track_to_global[track_id] = gid
        log.info(f"New person: track #{track_id} → global_id #{gid}")
        return gid, False

    def _search(
        self,
        body_emb: np.ndarray,
        face_emb: Optional[np.ndarray],
    ) -> Tuple[Optional[int], float]:
        """Return (best_global_id, distance) or (None, 1.0) if no match."""
        best_gid  = None
        best_dist = 1.0

        for gid, entry in self._gallery.items():
            mean_body = entry.mean_embedding()
            if mean_body is None:
                continue

            # Cosine distance = 1 - dot(a,b) for L2-normalised vectors
            body_dist = float(1.0 - np.dot(body_emb, mean_body))

            # Fuse with face distance if available
            face_dist = 1.0
            if face_emb is not None:
                mean_face = entry.mean_face_embedding()
                if mean_face is not None:
                    face_dist = float(1.0 - np.dot(face_emb, mean_face))
            # Weighted fusion: body 60%, face 40%
            alpha = 0.6 if face_emb is None or entry.mean_face_embedding() is None else 0.6
            beta  = 1.0 - alpha
            dist  = alpha * body_dist + beta * face_dist

            if dist < best_dist:
                best_dist = dist
                best_gid  = gid

        if best_dist < (1.0 - COSINE_THRESHOLD):
            return best_gid, best_dist
        return None, best_dist

    def _expire_gallery(self) -> None:
        expired = [gid for gid, e in self._gallery.items() if e.is_expired]
        for gid in expired:
            del self._gallery[gid]
            log.debug(f"Gallery entry #{gid} expired")
