"""Forgiving name matching: exact, then partial, then close spelling."""
from __future__ import annotations

import difflib
import re
import unicodedata

MIN_QUERY_CHARS = 2
FUZZY_CUTOFF = 0.75
TIE_MARGIN = 0.01


def normalize_text(value: str) -> str:
    """Lower-case, strip accents and drop everything but letters and digits: 'AC/DC' -> 'acdc'."""
    ascii_text = unicodedata.normalize("NFKD", value or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", ascii_text.lower())


def match_names(query: str, candidates: list[tuple[int, str]]) -> tuple[list[int], str]:
    """Return (matching ids, match type) where match type is exact, partial, fuzzy or none.

    Raises ValueError when the query has fewer than MIN_QUERY_CHARS letters or digits.
    """
    q = normalize_text(query)
    if len(q) < MIN_QUERY_CHARS:
        raise ValueError(f"Please give at least {MIN_QUERY_CHARS} letters or digits to search for.")
    normalized = [(cid, normalize_text(name)) for cid, name in candidates]

    exact = [cid for cid, name in normalized if name == q]
    if exact:
        return exact, "exact"
    partial = [cid for cid, name in normalized if name and q in name]
    if partial:
        return partial, "partial"
    # Close spelling: keep only the best-scoring name(s), so one typo doesn't pull in look-alikes.
    scores = {
        name: difflib.SequenceMatcher(None, q, name).ratio() for _, name in normalized if name
    }
    best = max(scores.values(), default=0.0)
    if best < FUZZY_CUTOFF:
        return [], "none"
    close = {name for name, score in scores.items() if best - score < TIE_MARGIN}
    fuzzy = [cid for cid, name in normalized if name in close]
    return fuzzy, "fuzzy"
