"""
api/app.py
FastAPI application factory.  Handles DB init on startup and mounts
all route groups.
"""
from __future__ import annotations
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from database.db_client import init_db
from Utils.logger import get_logger

log = get_logger("api.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    log.info("API starting up — initialising database …")
    await init_db()
    log.info("API ready")
    yield
    log.info("API shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="People Value System",
        description=(
            "Real-time people detection, tracking, and value estimation "
            "from surveillance camera feeds."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Allow all origins for development; tighten in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()