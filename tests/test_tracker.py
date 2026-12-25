"""
tests/test_tracker.py
Unit tests for TimeTracker dwell-time logic and ValueModel scoring.
No GPU or camera required.
"""
from __future__ import annotations
import time
from unittest.mock import patch

import pytest

from Models.tracking.tracker import Track
from Models.value.value_model import ValueModel
from pipeline.time_tracker import TimeTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_track(track_id: int, bbox=(100, 100, 200, 300)) -> Track:
    return Track(track_id=track_id, bbox=bbox, confidence=0.9)


# ---------------------------------------------------------------------------
# TimeTracker
# ---------------------------------------------------------------------------

class TestTimeTracker:

    def test_new_track_creates_record(self):
        tt = TimeTracker()
        tracks = [make_track(1)]
        records = tt.update(tracks)
        assert len(records) == 1
        assert records[0].track_id == 1

    def test_dwell_increases_over_time(self):
        tt = TimeTracker()
        t0 = time.time()
        tracks = [make_track(1)]

        with patch("pipeline.time_tracker.time") as mock_time:
            mock_time.time.return_value = t0
            tt.update(tracks)

            mock_time.time.return_value = t0 + 5.0
            records = tt.update(tracks)

        assert records[0].dwell_seconds == pytest.approx(5.0, abs=0.1)

    def test_exit_moves_to_exited(self):
        tt = TimeTracker()
        tracks = [make_track(1)]
        tt.update(tracks)
        # Next frame: track 1 gone
        tt.update([])
        exited = tt.pop_exited()
        assert len(exited) == 1
        assert exited[0].track_id == 1

    def test_pop_exited_clears_list(self):
        tt = TimeTracker()
        tt.update([make_track(1)])
        tt.update([])
        tt.pop_exited()          # first pop
        assert tt.pop_exited() == []

    def test_active_count(self):
        tt = TimeTracker()
        tt.update([make_track(1), make_track(2)])
        assert tt.active_count == 2

    def test_reset_clears_state(self):
        tt = TimeTracker()
        tt.update([make_track(1)])
        tt.reset()
        assert tt.active_count == 0


# ---------------------------------------------------------------------------
# ValueModel
# ---------------------------------------------------------------------------

class TestValueModel:

    def setup_method(self):
        self.vm = ValueModel()

    def test_zero_dwell_gives_low_score(self):
        pv = self.vm.score(1, dwell_seconds=0, current_zone="entrance")
        assert pv.value_score < 40
        assert pv.tier == "low"

    def test_long_dwell_high_value_zone_gives_high_score(self):
        pv = self.vm.score(99, dwell_seconds=600, current_zone="checkout")
        assert pv.value_score >= 70
        assert pv.tier == "high"

    def test_return_visitor_bonus(self):
        base  = self.vm.score(1, dwell_seconds=60, current_zone="zone_a", return_visitor=False)
        bonus = self.vm.score(1, dwell_seconds=60, current_zone="zone_a", return_visitor=True)
        assert bonus.value_score > base.value_score

    def test_score_capped_at_100(self):
        pv = self.vm.score(1, dwell_seconds=99999, current_zone="checkout", return_visitor=True)
        assert pv.value_score <= 100.0

    def test_score_non_negative(self):
        pv = self.vm.score(1, dwell_seconds=-10, current_zone="unknown")
        assert pv.value_score >= 0.0

    def test_tier_boundaries(self):
        assert self.vm.score(1, 600, "checkout").tier == "high"
        assert self.vm.score(1, 60,  "zone_a").tier   in ("low", "mid")
        assert self.vm.score(1, 0,   "entrance").tier == "low"