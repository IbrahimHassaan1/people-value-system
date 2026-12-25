"""
Utils/config_loader.py
Loads config.yaml and exposes it as a dot-accessible namespace.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Any

import yaml


class _Namespace:
    """Recursively wraps a dict so values are accessible as attributes."""

    def __init__(self, data: dict):
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, _Namespace(value))
            else:
                setattr(self, key, value)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Namespace({vars(self)})"

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"
_instance: _Namespace | None = None


def load_config(path: str | Path | None = None) -> _Namespace:
    """Return a singleton config namespace.  Pass *path* to override the
    default location (useful in tests)."""
    global _instance
    if _instance is not None and path is None:
        return _instance

    cfg_path = Path(path) if path else _CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    with cfg_path.open() as fh:
        raw = yaml.safe_load(fh)

    _instance = _Namespace(raw)
    return _instance


# Convenience singleton
config = load_config()