"""Preference storage, scoped by customer ID.

MEMORY_BACKEND=sqlite (default) keeps preferences in a file so they survive a restart.
MEMORY_BACKEND=memory keeps them in process memory (tests and throwaway demos).
"""
from __future__ import annotations

import logging
import sqlite3

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from src.config import Settings, get_settings
from src.memory.schemas import UserProfile, merge_preferences
from src.observability.tracing import traced

log = logging.getLogger(__name__)

PROFILE_KEY = "user_memory"


def namespace(customer_id: int) -> tuple[str, str]:
    return ("memory_profile", str(customer_id))


def build_store(settings: Settings | None = None) -> BaseStore:
    settings = settings or get_settings()
    backend = settings.memory_backend.lower()
    if backend == "memory":
        return InMemoryStore()
    if backend == "sqlite":
        from langgraph.store.sqlite import SqliteStore

        path = settings.memory_db_path
        path.parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by Gradio's worker threads; SqliteStore serialises access with a lock.
        conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        store = SqliteStore(conn)
        store.setup()
        log.info("memory store ready", extra={"fields": {"backend": "sqlite", "path": str(path)}})
        return store
    raise ValueError(f"MEMORY_BACKEND must be 'sqlite' or 'memory', not {settings.memory_backend!r}")


@traced("memory.get_profile", inputs=lambda i: {"customer_id": i.get("customer_id")})
def load_profile(store: BaseStore, customer_id: int) -> UserProfile:
    item = store.get(namespace(customer_id), PROFILE_KEY)
    if item is None:
        return UserProfile(customer_id=customer_id)
    return UserProfile.model_validate({**item.value, "customer_id": customer_id})


@traced("memory.merge_and_save", inputs=lambda i: {k: i.get(k) for k in ("customer_id", "new")})
def add_preferences(store: BaseStore, customer_id: int, new: list[str]) -> tuple[UserProfile, list[str]]:
    """Merge new preferences into the saved profile. Returns (profile, the entries actually added).

    Writes only when something was added, so an empty extraction never touches the store.
    """
    profile = load_profile(store, customer_id)
    merged = merge_preferences(profile.music_preferences, new)
    added = merged[len(profile.music_preferences):]
    if added:
        profile = UserProfile(customer_id=customer_id, music_preferences=merged)
        store.put(namespace(customer_id), PROFILE_KEY, profile.model_dump())
    return profile, added
