"""Backward-compatible entrypoint — prefer `src.app.main:app`."""

from src.app.main import app

__all__ = ["app"]
