"""
pipeline/time_tracker.py
Maintains per-track entry timestamps and computes dwell time.
Also resolves which zone each person currently occupies.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from Models.tracking.tracker import Track
from Utils.config_loader import config
from Utils.helpers import bbox_center, build_zone_map, resolve_zone
from Utils.helpers import ZoneMap
from Utils.logger import get_logger

log = get_logger("time_tracker")


@dataclass
class TrackRecord:
    """Per-person temporal record maintained across frames."""
    track_id: int
    entry_time: float = field(default_factory=time.time)
    last_seen: float  = field(default_factory=time.time)
    current_zone: str = "unknown"
    # Accumulated zone-time for multi-zone scoring
    zone_time: Dict[str, float] = field(default_factory=dict)

    @property
    def dwell_seconds(self) -> float:
        return self.last_seen - self.entry_time

    @property
    def dominant_zone(self) -> str:
        """Return the zone where this person spent the most time."""
        if not self.zone_time:
            return self.current_zone
        return max(self.zone_time, key=lambda z: self.zone_time[z])


class TimeTracker:
    """Tracks entry/exit times for every active track_id.

    Call ``update(tracks)`` once per frame; call ``pop_exited()`` to
    retrieve records for people who have left the scene.
    """

    def __init__(self):
        self._zone_map: ZoneMap = build_zone_map(config.zones)
        self._records: Dict[int, TrackRecord] = {}
        self._exited: List[TrackRecord] = []
        log.info(f"TimeTracker ready.  Zones: {list(self._zone_map.keys())}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, tracks: List[Track]) -> List[TrackRecord]:
        """Update internal state from the current frame's confirmed tracks.

        Returns the list of *active* TrackRecords (one per confirmed track).
        """
        now = time.time()
        active_ids: Set[int] = {t.track_id for t in tracks}

        # Detect exits: ids present last frame but not this frame
        departed = set(self._records.keys()) - active_ids
        for tid in departed:
            rec = self._records.pop(tid)
            rec.last_seen = now
            self._exited.append(rec)
            log.info(
                f"Track #{tid} exited — dwell: {rec.dwell_seconds:.1f}s  "
                f"dominant zone: {rec.dominant_zone}"
            )

        # Update or register arriving tracks
        for track in tracks:
            tid = track.track_id
            cx, cy = bbox_center(track.bbox)
            zone = resolve_zone((cx, cy), self._zone_map)

            if tid not in self._records:
                self._records[tid] = TrackRecord(track_id=tid, entry_time=now)
                log.info(f"Track #{tid} entered — zone: {zone}")

            rec = self._records[tid]
            # Accumulate time in current zone
            dt = now - rec.last_seen
            rec.zone_time[rec.current_zone] = rec.zone_time.get(rec.current_zone, 0.0) + dt
            rec.last_seen    = now
            rec.current_zone = zone

        return list(self._records.values())

    def pop_exited(self) -> List[TrackRecord]:
        """Return and clear all exited-person records since last call."""
        out, self._exited = self._exited, []
        return out

    def get_record(self, track_id: int) -> Optional[TrackRecord]:
        return self._records.get(track_id)

    @property
    def active_count(self) -> int:
        return len(self._records)

    def reset(self) -> None:
        self._records.clear()
        self._exited.clear()