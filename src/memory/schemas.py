"""Customer preference profile and the merge rule (set union, never remove)."""
from __future__ import annotations

import re

from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    customer_id: int
    music_preferences: list[str] = Field(default_factory=list)


class PreferenceExtraction(BaseModel):
    """What the memory model returns: only preferences the customer stated explicitly."""

    music_preferences: list[str] = Field(
        default_factory=list,
        description="Genres, artists, albums or songs the customer explicitly said they like. Empty if none.",
    )


MAX_PREFERENCE_LENGTH = 80


def clean_preference(value: str) -> str:
    """Trim, collapse inner whitespace and strip wrapping quotes and end punctuation."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    text = text.strip(" \"'`“”‘’").rstrip(" .!?,;:\"'`“”‘’")
    return text[:MAX_PREFERENCE_LENGTH]


def merge_preferences(existing: list[str], new: list[str]) -> list[str]:
    """Set union, case-insensitive. Existing entries keep their order and spelling; nothing is removed."""
    merged = list(existing)
    seen = {p.casefold() for p in existing}
    for item in new:
        cleaned = clean_preference(item)
        if cleaned and cleaned.casefold() not in seen:
            merged.append(cleaned)
            seen.add(cleaned.casefold())
    return merged


def format_preferences(preferences: list[str]) -> str:
    """The text placed in the music agent's prompt."""
    return "Known preferences: " + ", ".join(preferences) if preferences else ""
