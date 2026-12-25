"""
visualization/dashboard.py
Matplotlib-based rolling analytics dashboard — v2.

Panels:
  1. Occupancy            (live people count)
  2. Avg dwell time       (seconds)
  3. Avg value score      (0-100, tiered colour bands)
  4. Re-entries per frame (bar — re-identified returning visitors)
  5. Movement pattern mix (stacked area — % of people in each pattern)

Call ``update()`` each frame and ``render()`` / ``show()`` at the end.
"""
from __future__ import annotations
from collections import deque, Counter
from typing import Deque, Dict, List

import matplotlib
matplotlib.use("Agg")        # headless-safe; swap to "TkAgg" for live display
import matplotlib.pyplot as plt
import numpy as np

from pipeline.pipeline import FrameResult
from Models.movement.pattern_recognizer import MovementPattern

_PATTERN_COLOURS: Dict[str, str] = {
    MovementPattern.BROWSING:   "#378ADD",
    MovementPattern.LINGERING:  "#1D9E75",
    MovementPattern.STATIONARY: "#888780",
    MovementPattern.PURPOSEFUL: "#D8A630",
    MovementPattern.ERRATIC:    "#D85A30",
    MovementPattern.EXITING:    "#B5B5B5",
    MovementPattern.UNKNOWN:    "#444444",
}
_PATTERN_ORDER: List[str] = list(_PATTERN_COLOURS.keys())


class Dashboard:
    """Rolling time-series dashboard for live or post-run analysis."""

    WINDOW = 300   # number of frames to show in the rolling window

    def __init__(self):
        self._frames:      Deque[int]   = deque(maxlen=self.WINDOW)
        self._occupancy:   Deque[int]   = deque(maxlen=self.WINDOW)
        self._avg_dwell:   Deque[float] = deque(maxlen=self.WINDOW)
        self._avg_value:   Deque[float] = deque(maxlen=self.WINDOW)
        self._reentries:   Deque[int]   = deque(maxlen=self.WINDOW)
        self._pattern_pct: Deque[Dict[str, float]] = deque(maxlen=self.WINDOW)

        # Lifetime counters (not windowed)
        self._total_unique_global_ids: set = set()
        self._total_reentries: int = 0

    def update(self, result: FrameResult) -> None:
        """Ingest one FrameResult."""
        self._frames.append(result.frame_index)
        self._occupancy.append(result.occupancy)
        self._avg_dwell.append(result.avg_dwell)
        self._avg_value.append(result.avg_value)
        self._reentries.append(result.reentry_count)

        # Pattern distribution this frame (as % of current occupancy)
        counts = Counter(p.pattern.value for p in result.people)
        total  = max(len(result.people), 1)
        pct    = {k: counts.get(k, 0) / total * 100 for k in _PATTERN_ORDER}
        self._pattern_pct.append(pct)

        # Lifetime stats
        for p in result.people:
            if p.global_id not in self._total_unique_global_ids:
                self._total_unique_global_ids.add(p.global_id)
            if p.is_reentry:
                self._total_reentries += 1

    def render(self, output_path: str | None = None) -> plt.Figure:
        """Render a 5-panel figure and optionally save to *output_path*."""
        fig, axes = plt.subplots(5, 1, figsize=(12, 14), tight_layout=True,
                                  gridspec_kw={"height_ratios": [1, 1, 1, 0.7, 1.3]})
        fig.suptitle(
            f"People Value System — Analytics Dashboard   "
            f"(unique visitors: {len(self._total_unique_global_ids)}, "
            f"re-entries: {self._total_reentries})",
            fontweight="bold",
        )

        xs = list(self._frames)

        # Panel 1: Occupancy
        axes[0].plot(xs, list(self._occupancy), color="#378ADD", linewidth=1.5)
        axes[0].fill_between(xs, list(self._occupancy), alpha=0.15, color="#378ADD")
        axes[0].set_ylabel("Occupancy")
        axes[0].set_title("Live Occupancy")
        axes[0].grid(alpha=0.3)

        # Panel 2: Avg Dwell
        axes[1].plot(xs, list(self._avg_dwell), color="#1D9E75", linewidth=1.5)
        axes[1].fill_between(xs, list(self._avg_dwell), alpha=0.15, color="#1D9E75")
        axes[1].set_ylabel("Seconds")
        axes[1].set_title("Avg Dwell Time")
        axes[1].grid(alpha=0.3)

        # Panel 3: Avg Value Score
        axes[2].plot(xs, list(self._avg_value), color="#D85A30", linewidth=1.5)
        axes[2].fill_between(xs, list(self._avg_value), alpha=0.15, color="#D85A30")
        axes[2].axhspan(70, 100, color="#1D9E75", alpha=0.07)
        axes[2].axhspan(40, 70, color="#D8A630", alpha=0.07)
        axes[2].axhspan(0, 40, color="#888780", alpha=0.07)
        axes[2].set_ylabel("Score [0-100]")
        axes[2].set_title("Avg Value Score")
        axes[2].set_ylim(0, 100)
        axes[2].grid(alpha=0.3)

        # Panel 4: Re-entries per frame
        axes[3].bar(xs, list(self._reentries), color="#B5483D", width=1.0)
        axes[3].set_ylabel("Re-entries")
        axes[3].set_title("Re-identified Returning Visitors (per frame)")
        axes[3].grid(alpha=0.3)

        # Panel 5: Movement pattern mix (stacked area, % of occupancy)
        if self._pattern_pct:
            stacks = {k: [d.get(k, 0.0) for d in self._pattern_pct] for k in _PATTERN_ORDER}
            axes[4].stackplot(
                xs,
                *[stacks[k] for k in _PATTERN_ORDER],
                labels=_PATTERN_ORDER,
                colors=[_PATTERN_COLOURS[k] for k in _PATTERN_ORDER],
                alpha=0.85,
            )
            axes[4].legend(loc="upper left", fontsize=7, ncol=3, framealpha=0.9)
        axes[4].set_ylabel("% of people")
        axes[4].set_title("Movement Pattern Mix")
        axes[4].set_ylim(0, 100)
        axes[4].grid(alpha=0.3)

        for ax in axes:
            ax.set_xlabel("Frame")

        if output_path:
            fig.savefig(output_path, dpi=150)

        return fig

    def show(self) -> None:  # pragma: no cover
        """Display the figure interactively (blocks until closed)."""
        fig = self.render()
        plt.show()
        plt.close(fig)

    @property
    def unique_visitor_count(self) -> int:
        return len(self._total_unique_global_ids)

    @property
    def total_reentries(self) -> int:
        return self._total_reentries
