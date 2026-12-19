"""Download (once) and load the Chinook database into a shared in-memory SQLite engine."""
from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path

import requests
from sqlalchemy import Engine, create_engine
from sqlalchemy.pool import StaticPool

from src.config import get_settings

log = logging.getLogger(__name__)


def ensure_sql_file(url: str, path: Path, retries: int = 3, timeout: float = 60) -> Path:
    """Return the cached SQL script, downloading it first if it is not on disk yet."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(resp.content)
            tmp.replace(path)
            log.info("Downloaded Chinook SQL", extra={"fields": {"bytes": len(resp.content)}})
            return path
        except requests.RequestException:
            log.warning("Chinook download failed", extra={"fields": {"attempt": attempt}})
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def create_chinook_engine(sql_path: Path) -> Engine:
    """Create an in-memory SQLite engine and run the Chinook script into it.

    StaticPool keeps a single connection, so every session (and every thread)
    sees the same in-memory database.
    """
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    script = sql_path.read_bytes().decode("utf-8-sig")
    raw = engine.raw_connection()
    try:
        raw.driver_connection.executescript(script)
    finally:
        raw.close()
    return engine


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """The process-wide Chinook engine (downloaded and loaded on first use)."""
    settings = get_settings()
    path = ensure_sql_file(settings.chinook_sql_url, settings.chinook_sql_path)
    return create_chinook_engine(path)
