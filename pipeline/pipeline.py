"""
pipeline/pipeline.py
Full pipeline controller.  Wires together:
    VideoStream → Detector → TrackerStage → TimeTracker → ValueModel

Each call to ``process_frame()`` returns a ``FrameResult`` with all
per-person data ready for visualisation, API broadcast, or DB write.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from Models.value.value_model import PersonValue, ValueModel
from pipeline.detector import Detector
from pipeline.time_tracker import TimeTracker, TrackRecord
from pipeline.tracker import TrackerStage
from pipeline.video_stream import VideoStream
from Utils.logger import get_logger

log = get_logger("pipeline")


@dataclass
class PersonState:
    """Everything we know about one person in the current frame."""
    track_id: int
    bbox: tuple
    dwell_seconds: float
    current_zone: str
    value: PersonValue


@dataclass
class FrameResult:
    """All outputs for a single processed frame."""
    frame_index: int
    timestamp: float
    people: List[PersonState]
    fps: float = 0.0
    exited_records: List[TrackRecord] = field(default_factory=list)

    @property
    def occupancy(self) -> int:
        return len(self.people)

    @property
    def avg_dwell(self) -> float:
        if not self.people:
            return 0.0
        return sum(p.dwell_seconds for p in self.people) / len(self.people)

    @property
    def avg_value(self) -> float:
        if not self.people:
            return 0.0
        return sum(p.value.value_score for p in self.people) / len(self.people)


OnFrameCallback = Callable[[FrameResult, np.ndarray], None]


class Pipeline:
    """Real-time processing pipeline.

    Usage::

        pipe = Pipeline()
        pipe.run(on_frame=lambda result, frame: visualise(result, frame))

    Or frame-by-frame::

        pipe = Pipeline()
        for frame in VideoStream():
            result = pipe.process_frame(frame, frame_index)
            handle(result)
    """

    def __init__(self, source: str | int | None = None):
        self._detector     = Detector()
        self._tracker      = TrackerStage()
        self._time_tracker = TimeTracker()
        self._value_model  = ValueModel()
        self._source       = source
        self._running      = False
        log.info("Pipeline initialised")

    # ------------------------------------------------------------------
    # Single-frame processing
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
    ) -> FrameResult:
        """Run the full stack on one frame and return a FrameResult."""
        t0 = time.perf_counter()

        # 1. Detect
        detections = self._detector.run(frame)

        # 2. Track
        tracks = self._tracker.run(detections, frame)

        # 3. Time + zone
        active_records = self._time_tracker.update(tracks)
        exited         = self._time_tracker.pop_exited()

        # 4. Value scoring
        record_map = {r.track_id: r for r in active_records}
        people: List[PersonState] = []
        for track in tracks:
            rec = record_map.get(track.track_id)
            if rec is None:
                continue
            pv = self._value_model.score(
                track_id=track.track_id,
                dwell_seconds=rec.dwell_seconds,
                current_zone=rec.current_zone,
            )
            people.append(PersonState(
                track_id=track.track_id,
                bbox=track.bbox,
                dwell_seconds=rec.dwell_seconds,
                current_zone=rec.current_zone,
                value=pv,
            ))

        elapsed = time.perf_counter() - t0
        fps     = 1.0 / elapsed if elapsed > 0 else 0.0

        return FrameResult(
            frame_index=frame_index,
            timestamp=time.time(),
            people=people,
            fps=round(fps, 1),
            exited_records=exited,
        )

    # ------------------------------------------------------------------
    # Full-run loop
    # ------------------------------------------------------------------

    def run(
        self,
        on_frame: Optional[OnFrameCallback] = None,
        source: str | int | None = None,
        max_frames: int = 0,
    ) -> None:
        """Open *source* and process frames until end-of-stream or interrupt.

        Parameters
        ----------
        on_frame:
            Callback invoked with ``(FrameResult, bgr_frame)`` after
            each frame is processed.  Use for visualisation or saving.
        source:
            Override the source set at construction time.
        max_frames:
            Stop after this many frames (0 = unlimited; useful for tests).
        """
        src = source or self._source
        self._running = True
        frame_index   = 0

        try:
            with VideoStream(source=src) as stream:
                for frame in stream:
                    if not self._running:
                        break
                    if max_frames and frame_index >= max_frames:
                        break

                    result = self.process_frame(frame, frame_index)
                    log.debug(
                        f"Frame {frame_index:06d} | "
                        f"occupancy={result.occupancy} | "
                        f"fps={result.fps}"
                    )

                    if on_frame is not None:
                        on_frame(result, frame)

                    frame_index += 1
        except KeyboardInterrupt:
            log.info("Pipeline interrupted by user")
        finally:
            self._running = False
            log.info(f"Pipeline stopped after {frame_index} frames")

    def stop(self) -> None:
        """Signal the run-loop to exit cleanly."""
        self._running = False

    def reset(self) -> None:
        """Reset tracker and time-tracker state (e.g., between video files)."""
        self._tracker.reset()
        self._time_tracker.reset()