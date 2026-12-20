"""Safe query helpers. Every query goes through text() with bound parameters."""
from __future__ import annotations

import re
from typing import Any, Mapping

from sqlalchemy import Engine, bindparam, text

from src.db.loader import get_engine
from src.observability.tracing import traced

# Fixed count queries (table names can't be bound parameters, so they are spelled out).
COUNT_QUERIES = {
    "Artist": "SELECT COUNT(*) AS n FROM Artist",
    "Album": "SELECT COUNT(*) AS n FROM Album",
    "Track": "SELECT COUNT(*) AS n FROM Track",
    "Genre": "SELECT COUNT(*) AS n FROM Genre",
    "MediaType": "SELECT COUNT(*) AS n FROM MediaType",
    "Customer": "SELECT COUNT(*) AS n FROM Customer",
    "Employee": "SELECT COUNT(*) AS n FROM Employee",
    "Invoice": "SELECT COUNT(*) AS n FROM Invoice",
    "InvoiceLine": "SELECT COUNT(*) AS n FROM InvoiceLine",
}
MAX_DB_INT = 2**31 - 1


@traced("db.run_query", "retriever", lambda i: {"sql": i.get("sql"), "params": dict(i.get("params") or {})})
def run_query(
    sql: str,
    params: Mapping[str, Any] | None = None,
    *,
    expanding: tuple[str, ...] = (),
    engine: Engine | None = None,
) -> list[dict[str, Any]]:
    """Run one parameterised statement and return rows as dicts.

    Values are always passed as bound parameters. Names in ``expanding`` are
    list parameters for ``IN :name`` clauses.
    """
    stmt = text(sql)
    if expanding:
        stmt = stmt.bindparams(*(bindparam(name, expanding=True) for name in expanding))
    with (engine or get_engine()).connect() as conn:
        result = conn.execute(stmt, dict(params or {}))
        return [dict(row) for row in result.mappings()]


def normalize_phone(raw: str | None) -> str:
    """Keep digits only: '+1 (780) 434-4554' -> '17804344554'."""
    return re.sub(r"\D", "", raw or "")


def validate_positive_int(value: Any, name: str = "value") -> int:
    """Accept a positive integer (or a string of digits) and return it as int."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive whole number")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.strip().isdigit():
        number = int(value.strip())
    elif isinstance(value, float) and value.is_integer():
        number = int(value)
    else:
        raise ValueError(f"{name} must be a positive whole number")
    if not 1 <= number <= MAX_DB_INT:
        raise ValueError(f"{name} must be between 1 and {MAX_DB_INT}")
    return number


def health_check(engine: Engine | None = None) -> dict[str, Any]:
    """SELECT 1 plus a row count for every expected table."""
    try:
        run_query("SELECT 1 AS ok", engine=engine)
        counts = {
            table: run_query(sql, engine=engine)[0]["n"] for table, sql in COUNT_QUERIES.items()
        }
    except Exception as exc:  # noqa: BLE001 - report, don't raise
        return {"status": "error", "error": type(exc).__name__}
    status = "ok" if all(counts.values()) else "degraded"
    return {"status": status, "tables": counts}
