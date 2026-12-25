"""
pipeline/video_stream.py
Abstracts over OpenCV capture sources: webcam index, local video file,
or RTSP/HTTP stream URL.  Implements a context manager so capture is
always released cleanly.
"""
from __future__ import annotations
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

from Utils.config_loader import config
from Utils.logger import get_logger

log = get_logger("video_stream")


class VideoStream:
    """Iterator-based OpenCV capture wrapper.

    Usage (as context manager)::

        with VideoStream() as stream:
            for frame in stream:
                process(frame)

    Or manual::

        stream = VideoStream(source="video.mp4")
        stream.open()
        ok, frame = stream.read()
        stream.release()
    """

    def __init__(self, source: str | int | None = None):
        cam_cfg = config.camera
        self.source = source if source is not None else cam_cfg.source
        self._target_w: int = cam_cfg.width
        self._target_h: int = cam_cfg.height
        self._cap: cv2.VideoCapture | None = None

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "VideoStream":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.release()

    # ------------------------------------------------------------------
    # Iterator protocol
    # ------------------------------------------------------------------

    def __iter__(self) -> Generator[np.ndarray, None, None]:
        if self._cap is None:
            self.open()
        while True:
            ok, frame = self.read()
            if not ok:
                break
            yield frame

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open the capture device or file."""
        src = int(self.source) if str(self.source).isdigit() else self.source
        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source!r}")

        # Try to set resolution (ignored for file sources, applied for cameras)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._target_w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._target_h)
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info(f"Video source opened: {self.source!r}  ({actual_w}×{actual_h})")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read one frame.  Returns (ok, frame).  frame is BGR."""
        if self._cap is None:
            return False, None
        return self._cap.read()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            log.info("Video source released")

    @property
    def fps(self) -> float:
        if self._cap is None:
            return 0.0
        return self._cap.get(cv2.CAP_PROP_FPS) or 30.0

    @property
    def frame_count(self) -> int:
        """Total frames in a file source (-1 if live/unknown)."""
        if self._cap is None:
            return -1
        fc = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return fc if fc > 0 else -1

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()