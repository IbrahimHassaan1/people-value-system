"""
database/schemas.py
SQLAlchemy ORM table definitions for tracking data persistence.
"""
from __future__ import annotations
from datetime import datetime

from sqlalchemy import (
    Column, DateTime, Float, Integer, String, Boolean, func
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class VisitRecord(Base):
    """One row per completed visit (person exited or session ended)."""
    __tablename__ = "visit_records"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    track_id      = Column(Integer, nullable=False, index=True)
    session_id    = Column(String(64), nullable=True)        # for multi-camera grouping
    entry_time    = Column(DateTime, nullable=False)
    exit_time     = Column(DateTime, nullable=True)
    dwell_seconds = Column(Float,    nullable=False, default=0.0)
    dominant_zone = Column(String(64), nullable=True)
    value_score   = Column(Float,    nullable=False, default=0.0)
    tier          = Column(String(16), nullable=False, default="low")
    return_visitor= Column(Boolean,  nullable=False, default=False)
    created_at    = Column(DateTime, server_default=func.now())

    def __repr__(self) -> str:
        return (
            f"<VisitRecord id={self.id} track={self.track_id} "
            f"dwell={self.dwell_seconds:.1f}s score={self.value_score}>"
        )


class FrameSnapshot(Base):
    """Periodic snapshot of occupancy metrics (written every N frames)."""
    __tablename__ = "frame_snapshots"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    frame_index = Column(Integer,  nullable=False)
    timestamp   = Column(DateTime, nullable=False)
    occupancy   = Column(Integer,  nullable=False)
    avg_dwell   = Column(Float,    nullable=False)
    avg_value   = Column(Float,    nullable=False)
    fps         = Column(Float,    nullable=False)
    created_at  = Column(DateTime, server_default=func.now())