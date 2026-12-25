"""
visualization/heatmap.py
Accumulates foot-traffic positions over time and renders a spatial
density heatmap using matplotlib / OpenCV.
"""
from __future__ import annotations
from typing import List, Tuple

import cv2
import numpy as np

from pipeline.pipeline import FrameResult
from Utils.helpers import bbox_center


class HeatmapAccumulator:
    """Incrementally builds a spatial density map.

    Call ``update(result)`` every frame, then ``render(shape)`` to get
    a coloured BGR overlay that can be blended onto a reference frame.
    """

    def __init__(self, decay: float = 0.995):
        """
        Parameters
        ----------
        decay:
            Multiplicative decay applied each frame so old positions
            fade out.  1.0 = no decay (cumulative), <1 = decaying window.
        """
        self._decay   = decay
        self._density: np.ndarray | None = None

    def update(self, result: FrameResult, frame_shape: Tuple[int, int]) -> None:
        """Accumulate one frame's person positions into the density map."""
        h, w = frame_shape
        if self._density is None:
            self._density = np.zeros((h, w), dtype=np.float32)

        self._density *= self._decay

        for person in result.people:
            cx, cy = bbox_center(person.bbox)
            cx = max(0, min(cx, w - 1))
            cy = max(0, min(cy, h - 1))
            # Gaussian blob centred on the person's feet midpoint
            fy = min(person.bbox[3], h - 1)   # use bottom of box as foot proxy
            cv2.circle(self._density, (cx, fy), radius=40, color=1.0, thickness=-1)

    def render(self, frame_shape: Tuple[int, int], alpha: float = 0.5) -> np.ndarray:
        """Return a BGR heatmap image of size *frame_shape*."""
        h, w = frame_shape
        if self._density is None:
            return np.zeros((h, w, 3), dtype=np.uint8)

        # Normalise to 0-255
        d = self._density.copy()
        if d.max() > 0:
            d = d / d.max()
        heat_u8 = (d * 255).astype(np.uint8)

        # Apply colour map (JET: blue=low, red=high)
        coloured = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        return coloured

    def overlay_on(self, frame: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """Blend the heatmap onto *frame* and return the result."""
        h, w = frame.shape[:2]
        heat = self.render((h, w))
        return cv2.addWeighted(frame, 1 - alpha, heat, alpha, 0)

    def reset(self) -> None:
        self._density = None


def save_heatmap(
    accumulator: HeatmapAccumulator,
    frame_shape: Tuple[int, int],
    output_path: str,
) -> None:
    """Save the current heatmap to *output_path* as a PNG."""
    heat = accumulator.render(frame_shape)
    cv2.imwrite(output_path, heat)