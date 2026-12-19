"""The fixed JSON shape every tool returns, plus input/error handling shared by all tools.

{
  "status": "ok" | "not_found" | "invalid_input" | "error",
  "total_count": int,      # all matching rows in the database
  "returned_count": int,   # rows included in "results"
  "truncated": bool,       # true when total_count > returned_count
  "results": [ {...} ],
  "message": str,          # one plain sentence the agent can relay
  "summary": {...}         # optional: match details or totals
}
"""
from __future__ import annotations

import functools
import json
import logging
from typing import Any, Callable

from sqlalchemy.exc import SQLAlchemyError

from src.db.utils import validate_positive_int

log = logging.getLogger("src.tools")

DEFAULT_LIMIT = 20
MAX_LIMIT = 50


def envelope(
    status: str,
    results: list[dict[str, Any]] | None = None,
    *,
    total_count: int | None = None,
    message: str = "",
    summary: dict[str, Any] | None = None,
) -> str:
    results = results or []
    total = len(results) if total_count is None else total_count
    body: dict[str, Any] = {
        "status": status,
        "total_count": total,
        "returned_count": len(results),
        "truncated": total > len(results),
        "results": results,
        "message": message,
    }
    if summary is not None:
        body["summary"] = summary
    return json.dumps(body, ensure_ascii=False, default=str)


def clamp_limit(limit: Any) -> int:
    """Validate a result limit and cap it at MAX_LIMIT."""
    return min(validate_positive_int(limit, "limit"), MAX_LIMIT)


def tool_guard(func: Callable[..., str]) -> Callable[..., str]:
    """Turn bad input into invalid_input and database failures into error, and log the outcome."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            output = func(*args, **kwargs)
        except ValueError as exc:
            output = envelope("invalid_input", message=str(exc))
        except SQLAlchemyError:
            log.exception("Database error in tool", extra={"fields": {"tool": func.__name__}})
            output = envelope("error", message="The database could not be queried. Please try again.")
        body = json.loads(output)
        log.info(
            "tool_call",
            extra={"fields": {
                "tool": func.__name__,
                "status": body["status"],
                "total_count": body["total_count"],
                "returned_count": body["returned_count"],
            }},
        )
        return output

    return wrapper
