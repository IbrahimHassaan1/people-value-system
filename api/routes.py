"""
api/routes.py
FastAPI routes:
  GET  /status          — system health
  GET  /analytics       — aggregate DB summary
  GET  /visits          — recent visit records
  WS   /ws              — real-time frame results broadcast
"""
from __future__ import annotations
import asyncio
import json
from typing import List

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from database.db_client import get_recent_visits, get_summary
from Utils.logger import get_logger

log = get_logger("api.routes")
router = APIRouter()

# ---------------------------------------------------------------------------
# WebSocket connection manager
# ---------------------------------------------------------------------------

class ConnectionManager:
    def __init__(self):
        self._connections: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.append(ws)
        log.info(f"WS client connected — total: {len(self._connections)}")

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self._connections:
            self._connections.remove(ws)
        log.info(f"WS client disconnected — total: {len(self._connections)}")

    async def broadcast(self, payload: dict) -> None:
        """Broadcast a JSON payload to all connected clients."""
        if not self._connections:
            return
        text = json.dumps(payload)
        dead: List[WebSocket] = []
        for ws in self._connections:
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

@router.get("/status")
async def status():
    return {"status": "ok", "service": "People Value System"}


@router.get("/analytics")
async def analytics():
    try:
        summary = await get_summary()
        return JSONResponse(content=summary)
    except Exception as exc:
        log.error(f"Analytics error: {exc}")
        return JSONResponse(content={"error": str(exc)}, status_code=500)


@router.get("/visits")
async def visits(limit: int = 50):
    try:
        records = await get_recent_visits(limit=min(limit, 500))
        return JSONResponse(content={"visits": records, "count": len(records)})
    except Exception as exc:
        log.error(f"Visits fetch error: {exc}")
        return JSONResponse(content={"error": str(exc)}, status_code=500)


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            # Keep connection alive; actual broadcasts come from pipeline
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        manager.disconnect(ws)