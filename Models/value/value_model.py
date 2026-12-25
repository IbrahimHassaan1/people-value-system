"""
Models/value/value_model.py
Computes a value score [0-100] for each tracked person based on:
  - Dwell time (weighted 70 % by default)
  - Zone occupancy multiplier (20 %)
  - Return visit bonus (10 %)

All weights and thresholds are read from config.yaml so they can be
tuned without touching code.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict

from Utils.config_loader import config
from Utils.logger import get_logger

log = get_logger("value_model")


@dataclass
class PersonValue:
    """Computed value snapshot for one person at one point in time."""
    track_id: int
    dwell_seconds: float
    current_zone: str
    value_score: float          # 0-100
    tier: str                   # "low" | "mid" | "high"
    return_visitor: bool = False


class ValueModel:
    """Stateless scoring model — call ``score()`` on each frame update.

    The model is intentionally kept simple and interpretable:

        raw_score = (dwell_score * w_dwell
                     + zone_score  * w_zone
                     + return_score* w_return)

    Each component is normalised to [0, 1] before weighting so the
    final score is always in [0, 100].
    """

    def __init__(self):
        cfg = config.value
        self._low   = cfg.low_threshold       # seconds → low tier boundary
        self._mid   = cfg.mid_threshold
        self._high  = cfg.high_threshold
        self._w_dwell  = cfg.weight_dwell
        self._w_zone   = cfg.weight_zone
        self._w_return = cfg.weight_return

        # Zone multipliers (0-2 scale from config, normalised to 0-1 below)
        zm_raw: dict = vars(cfg.zone_multipliers)
        max_zm = max(zm_raw.values()) if zm_raw else 1.0
        self._zone_weights: Dict[str, float] = {
            k: v / max_zm for k, v in zm_raw.items()
        }
        log.debug(f"Zone weights: {self._zone_weights}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(
        self,
        track_id: int,
        dwell_seconds: float,
        current_zone: str,
        return_visitor: bool = False,
    ) -> PersonValue:
        """Compute and return a ``PersonValue`` for the given person state."""

        dwell_score  = self._dwell_score(dwell_seconds)
        zone_score   = self._zone_score(current_zone)
        return_score = 1.0 if return_visitor else 0.0

        raw = (
            dwell_score  * self._w_dwell
            + zone_score   * self._w_zone
            + return_score * self._w_return
        )
        value = round(min(100.0, raw * 100.0), 1)
        tier  = self._tier(value)

        return PersonValue(
            track_id=track_id,
            dwell_seconds=dwell_seconds,
            current_zone=current_zone,
            value_score=value,
            tier=tier,
            return_visitor=return_visitor,
        )

    def batch_score(self, track_states: list) -> list:
        """Score a list of dicts with keys: track_id, dwell_seconds,
        current_zone, return_visitor.  Returns list of PersonValue."""
        return [self.score(**s) for s in track_states]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _dwell_score(self, seconds: float) -> float:
        """Sigmoid-like normalisation capped at *high* threshold."""
        if seconds <= 0:
            return 0.0
        # Log scale so early seconds matter but long stays plateau
        norm = math.log1p(seconds) / math.log1p(self._high)
        return min(1.0, norm)

    def _zone_score(self, zone: str) -> float:
        """Look up the pre-normalised zone weight; default 0.5 for unknown."""
        return self._zone_weights.get(zone, 0.5)

    def _tier(self, score: float) -> str:
        if score >= 70:
            return "high"
        if score >= 40:
            return "mid"
        return "low"