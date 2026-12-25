"""
Utils/logger.py
Structured logging via loguru.  A single call to get_logger() returns a
context-bound logger; all output goes to stdout and the rotating file
configured in config.yaml.
"""
from __future__ import annotations
import sys
from pathlib import Path

from loguru import logger as _root

from Utils.config_loader import config

_initialised = False


def _init() -> None:
    global _initialised
    if _initialised:
        return

    log_cfg = config.logging
    level: str = getattr(log_cfg, "level", "INFO")
    log_file: str = getattr(log_cfg, "file", "data/logs/pvs.log")
    rotation: str = getattr(log_cfg, "rotation", "10 MB")

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    _root.remove()  # drop the default stderr sink
    _root.add(
        sys.stdout,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{line}</cyan> — {message}",
        colorize=True,
    )
    _root.add(
        log_file,
        level=level,
        rotation=rotation,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{line} — {message}",
        encoding="utf-8",
    )
    _initialised = True


def get_logger(name: str = "pvs"):
    """Return a loguru logger bound to *name*."""
    _init()
    return _root.bind(name=name)