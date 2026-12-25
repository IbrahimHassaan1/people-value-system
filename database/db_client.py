"""
database/db_client.py
Async SQLAlchemy client.  Handles table creation, session management,
and the two write paths (visit records + frame snapshots).
"""
from __future__ import annotations
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator, List, Optional

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy import select, func

from database.schemas import Base, FrameSnapshot, VisitRecord
from pipeline.time_tracker import TrackRecord
from Models.value.value_model import PersonValue
from Utils.config_loader import config
from Utils.logger import get_logger

log = get_logger("db_client")

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker | None = None


def _get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        url = config.database.url
        _engine = create_async_engine(url, echo=False, future=True)
        log.info(f"DB engine created: {url}")
    return _engine


def _get_session_factory() -> async_sessionmaker:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=_get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async DB session, auto-committing on success."""
    factory = _get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Create all tables if they don't exist."""
    engine = _get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    log.info("Database tables ensured")


async def save_visit(
    record: TrackRecord,
    value: Optional[PersonValue] = None,
    session_id: Optional[str] = None,
) -> VisitRecord:
    """Persist a completed visit record to the DB."""
    row = VisitRecord(
        track_id=record.track_id,
        session_id=session_id,
        entry_time=datetime.fromtimestamp(record.entry_time),
        exit_time=datetime.fromtimestamp(record.last_seen),
        dwell_seconds=record.dwell_seconds,
        dominant_zone=record.dominant_zone,
        value_score=value.value_score if value else 0.0,
        tier=value.tier if value else "low",
        return_visitor=value.return_visitor if value else False,
    )
    async with get_session() as session:
        session.add(row)
    log.debug(f"Saved visit for track #{record.track_id}")
    return row


async def save_snapshot(
    frame_index: int,
    timestamp: float,
    occupancy: int,
    avg_dwell: float,
    avg_value: float,
    fps: float,
) -> FrameSnapshot:
    """Persist an aggregate frame snapshot."""
    row = FrameSnapshot(
        frame_index=frame_index,
        timestamp=datetime.fromtimestamp(timestamp),
        occupancy=occupancy,
        avg_dwell=avg_dwell,
        avg_value=avg_value,
        fps=fps,
    )
    async with get_session() as session:
        session.add(row)
    return row


async def get_summary(limit: int = 100) -> dict:
    """Return aggregate analytics over the most recent *limit* visits."""
    async with get_session() as session:
        result = await session.execute(
            select(
                func.count(VisitRecord.id).label("total_visits"),
                func.avg(VisitRecord.dwell_seconds).label("avg_dwell"),
                func.avg(VisitRecord.value_score).label("avg_value"),
                func.max(VisitRecord.value_score).label("max_value"),
            )
        )
        row = result.one()
        return {
            "total_visits": row.total_visits or 0,
            "avg_dwell_seconds": round(row.avg_dwell or 0, 1),
            "avg_value_score": round(row.avg_value or 0, 1),
            "max_value_score": round(row.max_value or 0, 1),
        }


async def get_recent_visits(limit: int = 50) -> List[dict]:
    """Return the most recent *limit* visit records as dicts."""
    async with get_session() as session:
        result = await session.execute(
            select(VisitRecord)
            .order_by(VisitRecord.created_at.desc())
            .limit(limit)
        )
        rows = result.scalars().all()
        return [
            {
                "id": r.id,
                "track_id": r.track_id,
                "entry_time": r.entry_time.isoformat() if r.entry_time else None,
                "exit_time": r.exit_time.isoformat() if r.exit_time else None,
                "dwell_seconds": r.dwell_seconds,
                "dominant_zone": r.dominant_zone,
                "value_score": r.value_score,
                "tier": r.tier,
                "return_visitor": r.return_visitor,
            }
            for r in rows
        ]